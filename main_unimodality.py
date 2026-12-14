import argparse
import os
from datetime import datetime

import numpy as np
import torch
import torchvision
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from dataset.CremadDataset import CremadDataset
from dataset.AVEDataset import AVEDataset
from dataset.KSDataset import KSDataset

from models.basic_model import AClassifier, VClassifier
from utils.utils import setup_seed, weight_init
import tqdm

def adjust_lr(lr=1e-2, iter=None, max_iter=100, power=0.9, optimizer=None):
    cur_lr = 1e-4 + (lr - 1e-4)*((1-float(iter)/max_iter)**(power))
    for param_group in optimizer.param_groups:
        param_group['lr'] = cur_lr
    return cur_lr

def get_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--modality', default='audio', type=str, help='audio, visual, flow')
    parser.add_argument('--dataset', required=True, type=str,
                        help='VGGSound, KineticSound, CREMAD, AVE, UCF, ModelNet, KINECTSOUND')

    parser.add_argument('--batch_size', default=64, type=int)
    parser.add_argument('--epochs', default=100, type=int)
    parser.add_argument('--embed_dim', default=512, type=int)
    parser.add_argument('--fps', default=1, type=int, help='Extract how many frames in a second')
    parser.add_argument('--num_frame', default=None, type=int, help='use how many frames for train')

    parser.add_argument('--learning_rate', default=0.01, type=float, help='initial learning rate')
    parser.add_argument('--lr_decay_step', default=70, type=int, help='where learning rate decays')
    parser.add_argument('--lr_decay_ratio', default=0.1, type=float, help='decay coefficient')

    parser.add_argument('--ckpt_path', default='ckpt', type=str, help='path to save trained models')
    parser.add_argument('--train', action='store_true', help='turn on train mode')

    parser.add_argument('--logs_path', default='logs', type=str, help='path to save tensorboard logs')

    parser.add_argument('--random_seed', default=0, type=int)

    parser.add_argument('--gpu', type=int, default=None)
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')

    parser.add_argument('--data_root', type=str, default=None,
                        help='Dataset root path. Uses default if None.')
    parser.add_argument('--audio_path', type=str, default=None)
    parser.add_argument('--visual_path', type=str, default=None)
    parser.add_argument('--num_workers', default=4, type=int)
    parser.add_argument('--max_train_batches', default=-1, type=int)
    parser.add_argument('--max_eval_batches', default=-1, type=int)

    parser.set_defaults(train=True)
    args = parser.parse_args()
    if args.gpu is None:
        args.gpu = 1 if args.modality == 'visual' else 0
    if args.num_frame is None:
        args.num_frame = 3 if args.dataset == 'KINECTSOUND' else 1
    if args.dataset == 'CREMAD':
        root = args.data_root or 'datasets/cremad/CREMA-D'
        args.audio_path = args.audio_path or os.path.join(root, 'Audio-299')
        args.visual_path = args.visual_path or root
    return args


def train_epoch(args, epoch, model, device,
                dataloader, optimizer):
    criterion = nn.CrossEntropyLoss()

    model.train()
    print("Start training ... ")

    _loss = 0
    lr = adjust_lr(lr=args.learning_rate, iter=epoch, optimizer=optimizer)
    processed_batches = 0
    for step, (spec, image, label) in enumerate(tqdm.tqdm(dataloader)):
        if args.max_train_batches > 0 and step >= args.max_train_batches:
            break
        spec = spec.to(device)
        image = image.to(device)
        label = label.to(device)

        B = label.shape[0]
        optimizer.zero_grad()

        if args.modality == 'audio':
            a,out = model(spec.unsqueeze(1).float())
        elif args.modality == 'visual':
            v,out = model(image.float(), B)

        loss = criterion(out, label)
        loss.backward()
        optimizer.step()
        
        _loss += loss.item()
        processed_batches += 1
    return _loss / max(processed_batches, 1)


def valid(args, model, device, dataloader):
    softmax = nn.Softmax(dim=1)

    if args.dataset == 'VGGSound':
        n_classes = 309
    elif args.dataset == 'CREMAD':
        n_classes = 6
    elif args.dataset == 'AVE':
        n_classes = 28
    elif args.dataset == 'KINECTSOUND':
        n_classes = 33
    else:
        raise NotImplementedError('Unknown dataset: {}'.format(args.dataset))

    with torch.no_grad():
        model.eval()
        num = [0.0 for _ in range(n_classes)]
        acc = [0.0 for _ in range(n_classes)]

        for step, (spec, image, label) in enumerate(dataloader):
            if args.max_eval_batches > 0 and step >= args.max_eval_batches:
                break
            spec = spec.to(device)
            image = image.to(device)
            label = label.to(device)
            B = label.shape[0]

            if args.modality == 'audio':
                a,out = model(spec.unsqueeze(1).float())
            elif args.modality == 'visual':
                v,out = model(image.float(), B)

            prediction = softmax(out)
            for i in range(image.shape[0]):
                ma = np.argmax(prediction[i].cpu().data.numpy())
                num[label[i]] += 1.0
                if np.asarray(label[i].cpu()) == ma:
                    acc[label[i]] += 1.0
    return sum(acc) / sum(num)


def main():
    args = get_arguments()
    args.use_cuda = torch.cuda.is_available() and not args.no_cuda
    print(args)

    setup_seed(args.random_seed)

    device = torch.device('cuda:'+str(args.gpu) if args.use_cuda else 'cpu')
    
    if args.modality == 'audio':
        model = AClassifier(args)
    elif args.modality == 'visual':
        model = VClassifier(args)
    else:
        raise ValueError('Incorrect modality choice.')

    model.apply(weight_init)
    model.to(device)

    optimizer = optim.SGD(model.parameters(), lr=args.learning_rate, momentum=0.9)
    

    if args.dataset == 'VGGSound':
        train_dataset = VGGSound(args, mode='train')
        test_dataset = VGGSound(args, mode='test')
    elif args.dataset == 'CREMAD':
        train_dataset = CremadDataset(args, mode='train')
        test_dataset = CremadDataset(args, mode='test')
    elif args.dataset == 'AVE':
        train_dataset = AVEDataset(args, mode='train')
        test_dataset = AVEDataset(args, mode='test')
    elif args.dataset == 'KINECTSOUND':
        train_dataset = KSDataset(args, mode='train', data_path=args.data_root)
        test_dataset = KSDataset(args, mode='test', data_path=args.data_root)


    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                                  shuffle=True, pin_memory=True)
    test_dataloader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers,
                                 shuffle=False, pin_memory=False)

    if args.train:

        time_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        trainloss_file = args.logs_path + '/unimodality-' + args.modality + '/train_loss-' + args.dataset + '-frm' + str(args.num_frame) \
        + '-bsz' + str(args.batch_size) + '-lr' + str(args.learning_rate) + '-' + time_str + '.txt'
        if not os.path.exists(args.logs_path + '/unimodality-' + args.modality):
            os.makedirs(args.logs_path + '/unimodality-' + args.modality)

        save_path = args.ckpt_path + '/unimodality-' + args.modality + '/model-' + args.dataset + '-frm' + str(args.num_frame) + '-bsz' + \
                    str(args.batch_size) + '-lr' + str(args.learning_rate) + '-' + time_str
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        f_trainloss = open(trainloss_file, 'a')

        best_acc = -1.0
        for epoch in range(args.epochs):
            print('Epoch: {}: '.format(epoch))

            batch_loss = train_epoch(args, epoch, model, device,
                                     train_dataloader, optimizer)
            acc = valid(args, model, device, test_dataloader)
            print('epoch: ', epoch, 'acc: ', acc, 'loss: ', batch_loss)

            f_trainloss.write(str(epoch) +
                              "\t" + str(batch_loss) +
                              "\t" + str(acc) +
                              "\n")
            f_trainloss.flush()

            if acc > best_acc:
                best_acc = float(acc)

                print('Saving model....')
                torch.save(
                    {
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict()
                    },
                    os.path.join(save_path, 'best.pt')
                )
                print('Saved model!!!')
        f_trainloss.close()


if __name__ == '__main__':
    main()
