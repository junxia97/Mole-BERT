from random import shuffle
import multiprocessing as mp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import argparse
from loader import MoleculeDataset
from dataloader import DataLoaderMasking, DataLoaderMaskingPred#, DataListLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import numpy as np
from model import GNN, DiscreteGNN
import pandas as pd
from util import MaskAtom
from torch_geometric.nn import global_add_pool, global_mean_pool, global_max_pool
from torch.utils.tensorboard import SummaryWriter
import timeit
from vqvae import VectorQuantizer
import os
    
triplet_loss = nn.TripletMarginLoss(margin=1e-6, p=2)
criterion = nn.CrossEntropyLoss()

class graphcl(nn.Module):
    def __init__(self, gnn):
        super(graphcl, self).__init__()
        self.gnn = gnn
        self.pool = global_mean_pool
        self.projection_head = nn.Sequential(nn.Linear(300, 300), nn.ReLU(inplace=True), nn.Linear(300, 300))

    def forward_cl(self, x, edge_index, edge_attr, batch):
        x_node = self.gnn(x, edge_index, edge_attr)
        x = self.pool(x_node, batch)
        x = self.projection_head(x)
        return x_node, x

    def loss_cl(self, x1, x2):
        T = 0.1
        batch_size, _ = x1.size()
        x1_abs = x1.norm(dim=1)
        x2_abs = x2.norm(dim=1)

        sim_matrix = torch.einsum('ik,jk->ij', x1, x2) / torch.einsum('i,j->ij', x1_abs, x2_abs)
        sim_matrix = torch.exp(sim_matrix / T)
        pos_sim = sim_matrix[range(batch_size), range(batch_size)]
        loss = pos_sim / (sim_matrix.sum(dim=1) - pos_sim)
        loss = - torch.log(loss).mean()
        return loss

    def loss_tri(self, x, x1, x2):
        loss = triplet_loss(x, x1, x2)
        return loss


def compute_accuracy(pred, target):
    return float(torch.sum(torch.max(pred.detach(), dim = 1)[1] == target).cpu().item())/len(pred)

def train(args, epoch, model_list, tokenizer,vq_layer, dataset, optimizer_list, device):
    model, linear_pred_atoms1, linear_pred_bonds1, linear_pred_atoms2, linear_pred_bonds2 = model_list
    optimizer_model, optimizer_linear_pred_atoms1, optimizer_linear_pred_bonds1, optimizer_linear_pred_atoms2, optimizer_linear_pred_bonds2 = optimizer_list
    model.train()
    linear_pred_atoms1.train()
    linear_pred_bonds1.train()
    linear_pred_atoms2.train()
    linear_pred_bonds2.train()

    loss_accum = 0
    acc_node_accum = 0
    acc_edge_accum = 0
    
    g = torch.Generator(); g.manual_seed(args.seed if hasattr(args, "seed") else 0)
    perm = torch.randperm(len(dataset), generator=g).tolist()
    from torch.utils.data import Subset
    dataset1 = Subset(dataset, perm)
    dataset2 = Subset(dataset, perm)

    loader1 = DataLoaderMaskingPred(dataset1, batch_size=args.batch_size, shuffle = False, num_workers = args.num_workers, mask_rate=args.mask_rate1, mask_edge=args.mask_edge)
    loader2 = DataLoaderMaskingPred(dataset2, batch_size=args.batch_size, shuffle = False, num_workers = args.num_workers, mask_rate=args.mask_rate2, mask_edge=args.mask_edge)

    epoch_iter = tqdm(zip(loader1, loader2), desc="Iteration")
    for step, batch in enumerate(epoch_iter):
        batch1, batch2 = batch
        batch1 = batch1.to(device)
        batch2 = batch2.to(device)
        node_rep1, graph_rep1 = model.forward_cl(batch1.x, batch1.edge_index, batch1.edge_attr, batch1.batch)
        node_rep2, graph_rep2 = model.forward_cl(batch2.x, batch2.edge_index, batch2.edge_attr, batch2.batch)
        loss_cl = model.loss_cl(graph_rep1, graph_rep2)
        with torch.no_grad():
            batch_origin_x = batch1.x.clone()
            batch_origin_x[batch1.masked_atom_indices] = batch1.mask_node_label
            batch_origin_edge = batch1.edge_attr.clone()
            batch_origin_edge[batch1.connected_edge_indices] = batch1.mask_edge_label   
            batch_origin_edge[batch1.connected_edge_indices + 1] = batch1.mask_edge_label         
            atom_ids = tokenizer.get_codebook_indices(batch_origin_x, batch1.edge_index, batch_origin_edge,vq_layer)
            labels1 = atom_ids[batch1.masked_atom_indices].long()
            labels2 = atom_ids[batch2.masked_atom_indices].long()
            # shapes must match the checkpoint you load
            assert vq_layer.embeddings.weight.size(0) == args.num_tokens, \
            f"Vocab mismatch: expected {args.num_tokens}, got {vq_layer.embeddings.weight.size(0)}"
            assert vq_layer.embeddings.weight.size(1) == args.emb_dim, \
            f"Vocab mismatch: expected {args.emb_dim}, got {vq_layer.embeddings.weight.size(1)}"
            print("Batch", step, "labels1 range:",
            labels1.min().item(), labels1.max().item(), "of", args.num_tokens)

            _, graph_rep = model.forward_cl(batch_origin_x, batch1.edge_index, batch_origin_edge, batch1.batch)
        loss_tri = model.loss_tri(graph_rep, graph_rep1, graph_rep2)
        loss_tricl = loss_cl + 0.1 * loss_tri
        pred_node1 = linear_pred_atoms1(node_rep1[batch1.masked_atom_indices])
        loss_mask = criterion(pred_node1.double(), labels1)

        pred_node2 = linear_pred_atoms2(node_rep2[batch2.masked_atom_indices])
        loss_mask += criterion(pred_node2.double(), labels2)

        acc_node1 = compute_accuracy(pred_node1, labels1)
        acc_node2 = compute_accuracy(pred_node2, labels2)
        acc_node = (acc_node1 + acc_node2) * 0.5
        acc_node_accum += acc_node

        if args.mask_edge:
            masked_edge_index1 = batch1.edge_index[:, batch1.connected_edge_indices]
            edge_rep1 = node_rep1[masked_edge_index1[0]] + node_rep1[masked_edge_index1[1]]
            pred_edge1= linear_pred_bonds1(edge_rep1)
            loss_mask += criterion(pred_edge1.double(), batch1.mask_edge_label[:,0])

            masked_edge_index2 = batch2.edge_index[:, batch2.connected_edge_indices]
            edge_rep2 = node_rep2[masked_edge_index2[0]] + node_rep2[masked_edge_index2[1]]
            pred_edge2 = linear_pred_bonds2(edge_rep2)
            loss_mask += criterion(pred_edge2.double(), batch2.mask_edge_label[:,0])

            acc_edge1 = compute_accuracy(pred_edge1, batch1.mask_edge_label[:,0])
            acc_edge2 = compute_accuracy(pred_edge2, batch2.mask_edge_label[:,0])
            acc_edge = (acc_edge1 + acc_edge2) * 0.5
            acc_edge_accum += acc_edge

        loss = loss_tricl + loss_mask
        optimizer_model.zero_grad()
        optimizer_linear_pred_atoms1.zero_grad()
        optimizer_linear_pred_bonds1.zero_grad()
        optimizer_linear_pred_atoms2.zero_grad()
        optimizer_linear_pred_bonds2.zero_grad()

        loss.backward()

        optimizer_model.step()
        optimizer_linear_pred_atoms1.step()
        optimizer_linear_pred_bonds1.step()
        optimizer_linear_pred_atoms2.step()
        optimizer_linear_pred_bonds2.step()

        loss_accum += float(loss.cpu().item())
        epoch_iter.set_description(f"Epoch: {epoch} tloss: {loss:.4f} tacc: {acc_node:.4f}")

    return loss_accum/step, acc_node_accum/step, acc_edge_accum/step

def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch implementation of pre-training of graph neural networks')
    parser.add_argument('--device', type=int, default=0,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='input batch size for training (default: 256)')
    parser.add_argument('--epochs', type=int, default=100,
                        help='number of epochs to train (default: 100)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='learning rate (default: 0.001)')
    parser.add_argument('--decay', type=float, default=0,
                        help='weight decay (default: 0)')
    parser.add_argument('--num_layer', type=int, default=5,
                        help='number of GNN message passing layers (default: 5).')
    parser.add_argument('--emb_dim', type=int, default=300,
                        help='embedding dimensions (default: 300)')
    parser.add_argument('--num_tokens', type=int, default=512,
                        help='number of atom tokens (default: 512)') 
    parser.add_argument("--epochth", type=int, default=60)
    parser.add_argument("--edge", type=int, default=1)
    parser.add_argument('--dropout_ratio', type=float, default=0,
                        help='dropout ratio (default: 0)')
    parser.add_argument('--mask_rate1', type=float, default=0.15,
                        help='dropout ratio (default: 0.15)')
    parser.add_argument('--mask_rate2', type=float, default=0.30,
                        help='dropout ratio (default: 0.30)')
    parser.add_argument('--mask_edge', type=int, default=1,
                        help='whether to mask edges or not together with atoms')
    parser.add_argument('--JK', type=str, default="last",
                        help='how the node features are combined across layers. last, sum, max or concat')
    parser.add_argument('--dataset', type=str, default = 'zinc_standard_agent', help='root directory of dataset for pretraining')
    parser.add_argument('--input_model_file', type=str, default = '', help='load pretrained model checkpoint')
    parser.add_argument('--output_model_file', type=str, default = './model_gin/', help='filename to output the model')
    parser.add_argument('--gnn_type', type=str, default="gin")
    parser.add_argument('--seed', type=int, default=0, help = "Seed for splitting dataset.")
    parser.add_argument('--num_workers', type=int, default = 8, help='number of workers for dataset loading')
    args = parser.parse_args()

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    dataset = MoleculeDataset("./dataset/" + args.dataset, dataset=args.dataset) 
    gnn = GNN(args.num_layer, args.emb_dim, JK = args.JK, drop_ratio = args.dropout_ratio, gnn_type = args.gnn_type)
    model = graphcl(gnn).to(device)
    # make sure the paramaters are frozen
    tokenizer = DiscreteGNN(args.num_layer, args.emb_dim, args.num_tokens, gnn_type = args.gnn_type).to(device)
    tokenizer.from_pretrained(f"./checkpoints/vqencoder.pth")
    for p in tokenizer.parameters():
        p.requires_grad =  False

    vq_layer = VectorQuantizer(args.emb_dim, args.num_tokens, commitment_cost = 0.25).to(device)
    vq_layer.from_pretrained(f"./checkpoints/vqquantizer.pth")
    for p in vq_layer.parameters():
        p.requires_grad = False
    
    if not args.input_model_file == "":
        model.gnn.from_pretrained(args.input_model_file)

    linear_pred_atoms1 = torch.nn.Linear(args.emb_dim, 512).to(device)
    linear_pred_bonds1 = torch.nn.Linear(args.emb_dim, 4).to(device)
    linear_pred_atoms2 = torch.nn.Linear(args.emb_dim, 512).to(device)
    linear_pred_bonds2 = torch.nn.Linear(args.emb_dim, 4).to(device)
    model_list = [model, linear_pred_atoms1, linear_pred_bonds1, linear_pred_atoms2, linear_pred_bonds2]

    #set up optimizers
    optimizer_model = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_linear_pred_atoms1 = optim.Adam(linear_pred_atoms1.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_linear_pred_bonds1 = optim.Adam(linear_pred_bonds1.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_linear_pred_atoms2 = optim.Adam(linear_pred_atoms2.parameters(), lr=args.lr, weight_decay=args.decay)
    optimizer_linear_pred_bonds2 = optim.Adam(linear_pred_bonds2.parameters(), lr=args.lr, weight_decay=args.decay)

    optimizer_list = [optimizer_model, optimizer_linear_pred_atoms1, optimizer_linear_pred_bonds1, optimizer_linear_pred_atoms2, optimizer_linear_pred_bonds2]
    train_acc_list = []
    train_loss_list = []

    for epoch in range(1, args.epochs+1):
        # print("====epoch==== " + str(epoch))
        train_loss, train_acc_atom, train_acc_bond = train(args, epoch, model_list, tokenizer,vq_layer, dataset, optimizer_list, device)
        # print(train_loss, train_acc_atom, train_acc_bond)
        train_loss_list.append(train_loss)
        train_acc_list.append(train_acc_atom)    
    if not args.output_model_file == "":
        base_dir = "/work2/10797/yiyisuperyi/stampede3/Mole-BERT/model_gin" 
        save_dir = os.path.join(base_dir,args.output_model_file)
        os.makedirs(save_dir,exist_ok = True)
        save_path = os.path.join(save_dir, "Mole-BERT.pth")    
        torch.save(model.gnn.state_dict(), save_path)
        log_path = os.path.join(save_dir,'logs.csv')
        df = pd.DataFrame({'train_acc':train_acc_list,'train_loss':train_loss_list})
        df.to_csv(log_path,index=False)   

    

if __name__ == "__main__":
    main()