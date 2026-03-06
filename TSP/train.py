import torch
from torch.optim import Adam as Optimizer
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import yaml
import datetime
import os
import time
from tqdm import trange

from generate_data import generate_tsp_data, TSPDataset
from TSPModel import TSPModel
from TSPEnv import TSPEnv
from utils import rollout, check_feasible, Logger, seed_everything


def softmax(x):
    return np.exp(x) / np.sum(np.exp(x), axis=0)

def test_rollout(loader, env, model):
    instance_costs = []
    start = time.time()

    for batch in loader:
        env.load_random_problems(batch)
        reset_state, _, _ = env.reset()
        model.eval()
        # greedy rollout
        with torch.no_grad():
            model.pre_forward(reset_state)
            solutions, probs, rewards = rollout(model=model, env=env, eval_type='greedy')
        # check feasible
        check_feasible(solutions[0:1])
        batch_cost = -rewards.max(1)[0]
        batch_cost = batch_cost.cpu().numpy().tolist()
        instance_costs.extend(batch_cost)

    end = time.time()
    t = float(end - start)
    avg = np.mean(instance_costs)
    std = np.std(instance_costs)

    return avg, std, t

def validate(model, multiple_width, device):
    # Initialize env
    env = TSPEnv(multi_width=multiple_width, device=device)

    # validation dataset
    val_u = TSPDataset('data/tsp_uniform100_1000_seed1234.pkl', num_samples=1000)
    val_u_loader = DataLoader(val_u, batch_size=1000)
    val_c = TSPDataset('data/tsp_cluster100_1000_seed1234.pkl', num_samples=1000)
    val_c_loader = DataLoader(val_c, batch_size=1000)
    val_m = TSPDataset('data/tsp_mixed100_1000_seed1234.pkl', num_samples=1000)
    val_m_loader = DataLoader(val_m, batch_size=1000)

    # validate
    val_u_cost, val_u_std, val_u_t = test_rollout(val_u_loader, env, model)
    val_c_cost, val_c_std, val_c_t = test_rollout(val_c_loader, env, model)
    val_m_cost, val_m_std, val_m_t = test_rollout(val_m_loader, env, model)

    avg_cost_list = [val_u_cost, val_c_cost, val_m_cost]
    std_cost_list = [val_u_std, val_c_std, val_m_std]	
    time_cost_list = [val_u_t, val_c_t, val_m_t]

    return avg_cost_list, std_cost_list, time_cost_list

def train(model, start_steps, train_steps, train_batch_size, problem_size, distribution, multiple_width, scale_norm, lr, device, logger, fileLogger, dir_path, log_step):
    # Initialize env
    env = TSPEnv(multi_width=multiple_width, device=device)
    distribution_ = distribution.copy()
    gaps = np.array([1, 1, 1])
    optimizer = Optimizer(model.parameters(), lr=lr, weight_decay=1e-6)
    # REINFORCE training
    for i in trange(start_steps, train_steps + 1, initial=start_steps):
        model.train()

        dis = np.random.choice(['uniform', 'cluster', 'mixed'], size=1, p=softmax(gaps))
        distribution_['data_type'] = dis

        batch = generate_tsp_data(batch_size=train_batch_size, problem_size=problem_size, distribution=distribution_)
        env.load_random_problems(batch)
        reset_state, _, _ = env.reset()

        model.pre_forward(reset_state)
        solutions, probs, rewards = rollout(model=model, env=env, eval_type='sample')
        # check feasible
        check_feasible(solutions[0:1])

        optimizer.zero_grad()
        # POMO
        bl_val = rewards.mean(dim=1)[:, None]
        log_prob = probs.log().sum(dim=1)
        advantage = rewards - bl_val
        J = - advantage * log_prob
        if scale_norm:
            norm_fac = advantage.max(dim=1)[0][:, None]
            # norm_fac = (advantage ** 2).mean(dim=1)
            if (norm_fac != 0.).all():
                J = J / norm_fac
        J = J.mean()

        # print("training length: {:.4f}".format(-rewards.max(1)[0].mean()))
        J.backward()
        optimizer.step()

        # validation and log
        if (i + 1) % log_step == 0:
            avg_list, std_list, t_list = validate(model, multiple_width, device)
            fileLogger.log(avg_list, std_list, t_list, J.item(), lr, i)
            if logger is not None:
                # TensorBoard
                logger.add_scalar('Training/Loss', J.item(), i)
                logger.add_scalar('Validation/Val_uniform_cost', avg_list[0], i)
                logger.add_scalar('Validation/Val_cluster_cost', avg_list[1], i)
                logger.add_scalar('Validation/Val_mixed_cost', avg_list[2], i)
                logger.add_scalar('Learning Rate', lr, i)

                for name, param in model.named_parameters():
                    if param.grad is not None:
                        logger.add_histogram(name, param.data.cpu().numpy(), i)
                        logger.add_histogram(f'Gradients/{name}', param.grad.data.cpu().numpy(), i)
            checkpoint_dict = {
                    'step': i,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()
                }
            torch.save(checkpoint_dict, dir_path + '/model_epoch_{}.pt'.format(int((i + 1) / log_step)))

            # sample dis
            opts = np.array([7.753418, 3.667576, 6.729566])
            vals = np.array(avg_list)
            gaps = (vals - opts) / opts


if __name__ == "__main__":
    with open('config.yml', 'r', encoding='utf-8') as config_file:
        config = yaml.load(config_file.read(), Loader=yaml.FullLoader)
    
    # params
    name = config['name']
    seed = config['seed']
    device = "cuda:{}".format(config['cuda_device_num']) if config['use_cuda'] else 'cpu'
    logger_name = config['logger']
    load_checkpoint = config['load_checkpoint']
    problem_size = config['params']['problem_size']
    multiple_width = config['params']['multiple_width']
    scale_norm = config['params']['scale_norm']
    distribution = config['distribution']
    start_steps = config['params']['start_steps']
    train_steps = config['params']['train_steps']
    train_batch_size = config['params']['train_batch_size']
    lr = config['params']['learning_rate']
    log_step = config['params']['log_step']
    model_params = config['model_params']

    seed_everything(seed)

    ts = datetime.datetime.utcnow() + datetime.timedelta(hours=+8)
    ts_name = f'-ts{ts.month}-{ts.day}-{ts.hour}-{ts.minute}-{ts.second}'
    dir_path = 'weights/{}_{}'.format(name, ts_name)
    log_path = 'log/{}_{}'.format(name, ts_name)
    os.mkdir(dir_path)
    os.mkdir(log_path)

    # Initialize logger
    if(logger_name == 'tensorboard'):
        logger = SummaryWriter(log_dir=log_path)
    else:
        logger = None
    # Initialize fileLogger
    filename = 'log/{}_{}.log'.format(name, ts_name)
    fileLogger = Logger(filename, config)

    # Initialize model and baseline
    model = TSPModel(**model_params)

    if load_checkpoint is not None:
        checkpoint = torch.load(load_checkpoint, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    # Training
    train(model=model,
          start_steps=start_steps,
          train_steps=train_steps,
          train_batch_size=train_batch_size, 
          problem_size=problem_size,
          distribution=distribution,
          multiple_width=multiple_width, 
          scale_norm=scale_norm,
          lr=lr,
          device=device,
          logger=logger,
          fileLogger=fileLogger,
          dir_path=dir_path,
          log_step=log_step)

    if(logger_name == 'tensorboard'):
        logger.close()