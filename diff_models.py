from layers import *


class Guide_diff(nn.Module):
    def __init__(self, config, inputdim=1, target_dim=36, is_itp=False):
        super().__init__()
        self.channels = config["channels"]
        self.is_itp = is_itp
        self.itp_channels = None
        if self.is_itp:
            self.itp_channels = config["channels"]
            self.itp_projection = Conv1d_with_init(inputdim-1, self.itp_channels, 1)

            self.itp_modeling = GuidanceConstruct(channels=self.itp_channels, nheads=config["nheads"], target_dim=target_dim,
                                            order=2, include_self=True, device=config["device"], is_adp=config["is_adp"],
                                            adj_file=config["adj_file"], proj_t=config["proj_t"])
            self.cond_projection = Conv1d_with_init(config["side_dim"], self.itp_channels, 1)
            self.itp_projection2 = Conv1d_with_init(self.itp_channels, 1, 1)

        self.diffusion_embedding = DiffusionEmbedding(
            num_steps=config["num_steps"],
            embedding_dim=config["diffusion_embedding_dim"],
        )

        if config["adj_file"] == 'AQI36':
            self.adj = get_adj_AQI36()
        elif config["adj_file"] == 'metr-la':
            self.adj = get_similarity_metrla(thr=0.1)
        elif config["adj_file"] == 'pems-bay':
            self.adj = get_similarity_pemsbay(thr=0.1)
        elif config["adj_file"] == 'pems-08':
            self.adj = get_similarity_pems08(thr=0.1)
        elif config["adj_file"] == 'pems-04':
            self.adj = get_similarity_pems04(thr=0.1)
        elif config["adj_file"] == 'weather':
            self.adj = generate_sparse_symmetric_matrix(size=21,sparsity=0.7)
        elif config["adj_file"] == 'ettm2':
            self.adj = generate_sparse_symmetric_matrix(size=7,sparsity=0.5)
        elif config["adj_file"] =='exchange-rate':
            self.adj = generate_sparse_symmetric_matrix(size=8,sparsity=0.5)
        self.device = config["device"]
        self.support = compute_support_gwn(self.adj, device=config["device"])
        self.is_adp = config["is_adp"]
        if self.is_adp:
            node_num = self.adj.shape[0]
            self.nodevec1 = nn.Parameter(torch.randn(node_num, 10).to(self.device), requires_grad=True).to(self.device)
            self.nodevec2 = nn.Parameter(torch.randn(10, node_num).to(self.device), requires_grad=True).to(self.device)
            self.support.append([self.nodevec1, self.nodevec2])

        self.input_projection = Conv1d_with_init(inputdim, self.channels, 1)
        self.output_projection1 = Conv1d_with_init(self.channels, self.channels, 1)
        self.output_projection2 = Conv1d_with_init(self.channels, 1, 1)
        nn.init.zeros_(self.output_projection2.weight)

        self.residual_layers = nn.ModuleList(
            [
                NoiseProject(
                    side_dim=config["side_dim"],
                    channels=self.channels,
                    diffusion_embedding_dim=config["diffusion_embedding_dim"],
                    nheads=config["nheads"],
                    target_dim=target_dim,
                    proj_t=config["proj_t"],
                    is_adp=config["is_adp"],
                    device=config["device"],
                    adj_file=config["adj_file"],
                    is_cross_t=config["is_cross_t"],
                    is_cross_s=config["is_cross_s"],
                )
                for _ in range(config["layers"])
            ]
        )


    def forward(self, x, diffusion_step ,side_info, itp_x, cond_mask): 
        if self.is_itp:
            x = torch.cat([x, itp_x], dim=1)
        B, inputdim, K, L = x.shape
        x = x.reshape(B, inputdim, K * L)
        x = self.input_projection(x)
        x = F.relu(x)
        x = x.reshape(B, self.channels, K, L)

        if self.is_itp:
            itp_x = itp_x.reshape(B, inputdim-1, K * L)
            itp_x = self.itp_projection(itp_x)
            itp_cond_info = side_info.reshape(B, -1, K * L)
            itp_cond_info = self.cond_projection(itp_cond_info)
            itp_x = itp_x + itp_cond_info
            itp_x = self.itp_modeling(itp_x, [B, self.itp_channels, K, L], self.support)
            itp_x = F.relu(itp_x)
            itp_x = itp_x.reshape(B, self.itp_channels, K, L)

        diffusion_emb = self.diffusion_embedding(diffusion_step)

        skip = []
        for i in range(len(self.residual_layers)):
            x, skip_connection = self.residual_layers[i](x, side_info, diffusion_emb, itp_x, self.support)
            skip.append(skip_connection)

        x = torch.sum(torch.stack(skip), dim=0) / math.sqrt(len(self.residual_layers))
        x = x.reshape(B, self.channels, K * L)
        x = self.output_projection1(x)  # (B,channel,K*L)
        x = F.relu(x)
        x = self.output_projection2(x)  # (B,1,K*L)
        x = x.reshape(B, K, L)
        return x


class NoiseProject(nn.Module):
    def __init__(self, side_dim, channels, diffusion_embedding_dim, nheads, target_dim, proj_t, order=2, include_self=True,
                 device=None, is_adp=False, adj_file=None, is_cross_t=False, is_cross_s=True):
        super().__init__()
        self.diffusion_projection = nn.Linear(diffusion_embedding_dim, channels)
        self.cond_projection = Conv1d_with_init(side_dim, 2 * channels, 1)
        self.mid_projection = Conv1d_with_init(channels, 2 * channels, 1)
        self.output_projection = Conv1d_with_init(channels, 2 * channels, 1)

        self.forward_time = TemporalLearning(channels=channels, nheads=nheads, is_cross=is_cross_t)
        self.forward_feature = SpatialLearning(channels=channels, nheads=nheads, target_dim=target_dim,
                                               order=order, include_self=include_self, device=device, is_adp=is_adp,
                                               adj_file=adj_file, proj_t=proj_t, is_cross=is_cross_s)

    def forward(self, x, side_info, diffusion_emb, itp_info, support):
        B, channel, K, L = x.shape
        base_shape = x.shape
        x = x.reshape(B, channel, K * L)
        diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1)  # (B,channel,1)
        y = x + diffusion_emb
        
        y = self.forward_time(y, base_shape, itp_info)
        y = self.forward_feature(y, base_shape, support, itp_info)  # (B,channel,K*L)
        y = self.mid_projection(y)  # (B,2*channel,K*L)

        _, side_dim, _, _ = side_info.shape
        side_info = side_info.reshape(B, side_dim, K * L)
        side_info = self.cond_projection(side_info)  # (B,2*channel,K*L)
        y = y + side_info

        gate, filter = torch.chunk(y, 2, dim=1)
        y = torch.sigmoid(gate) * torch.tanh(filter)  # (B,channel,K*L)
        y = self.output_projection(y)

        residual, skip = torch.chunk(y, 2, dim=1)
        x = x.reshape(base_shape)
        residual = residual.reshape(base_shape)
        skip = skip.reshape(base_shape)

        return (x + residual) / math.sqrt(2.0), skip

####################################################################################

# from typing import Optional
# import torch
# from torch import nn, Tensor
# from torch.nn import LayerNorm
# from torch_geometric.typing import OptTensor
# from tsl.nn.base import StaticGraphEmbedding
# from tsl.nn.blocks.encoders import MLP

# from spin_layers import PositionalEncoder, TemporalGraphAdditiveAttention



# class SPINModel(nn.Module):

#     def __init__(self, input_size: int,
#                  hidden_size: int,
#                  n_nodes: int,
#                  u_size: Optional[int] = None,
#                  output_size: Optional[int] = None,
#                  temporal_self_attention: bool = True,
#                  reweight: Optional[str] = 'softmax',
#                  n_layers: int = 4,
#                  eta: int = 3,
#                  message_layers: int = 1):
#         super(SPINModel, self).__init__()
#         self.diffusion_projection = nn.Linear(128,36)
#         self.diffusion_embedding = DiffusionEmbedding(
#             num_steps=100,
#             embedding_dim=128,
#         )
#         u_size = u_size or input_size
#         output_size = output_size or input_size
#         self.n_nodes = n_nodes
#         self.n_layers = n_layers
#         self.eta = eta
#         self.temporal_self_attention = temporal_self_attention

#         self.u_enc = PositionalEncoder(in_channels=u_size,
#                                        out_channels=hidden_size,
#                                        n_layers=2,
#                                        n_nodes=n_nodes)

#         self.h_enc = MLP(input_size, hidden_size, n_layers=2)
#         self.h_norm = LayerNorm(hidden_size)

#         self.valid_emb = StaticGraphEmbedding(n_nodes, hidden_size)
#         self.mask_emb = StaticGraphEmbedding(n_nodes, hidden_size)

#         self.x_skip = nn.ModuleList()
#         self.encoder, self.readout = nn.ModuleList(), nn.ModuleList()
#         for l in range(n_layers):
#             x_skip = nn.Linear(input_size, hidden_size)
#             encoder = TemporalGraphAdditiveAttention(
#                 input_size=hidden_size,
#                 output_size=hidden_size,
#                 msg_size=hidden_size,
#                 msg_layers=message_layers,
#                 temporal_self_attention=temporal_self_attention,
#                 reweight=reweight,
#                 mask_temporal=True,
#                 mask_spatial=l < eta,
#                 norm=True,
#                 root_weight=True,
#                 dropout=0.0
#             )
#             readout = MLP(hidden_size, hidden_size, output_size,
#                           n_layers=2)
#             self.x_skip.append(x_skip)
#             self.encoder.append(encoder)
#             self.readout.append(readout)

#     def forward(self, x: Tensor, u: Tensor, mask: Tensor,diffusion_step,
#                 edge_index: Tensor, edge_weight: OptTensor = None,
#                 node_index: OptTensor = None, target_nodes: OptTensor = None):
#         if target_nodes is None:
#             target_nodes = slice(None)
#         diffusion_emb = self.diffusion_embedding(diffusion_step) #(B,128)
#         diffusion_emb = self.diffusion_projection(diffusion_emb).unsqueeze(-1).unsqueeze(-1) #(B,36,1,1)
#         x = x + diffusion_emb #(B,T,N,F)
#         # Whiten missing values
#         x = x * mask

#         # POSITIONAL ENCODING #################################################
#         # Obtain spatio-temporal positional encoding for every node-step pair #
#         # in both observed and target sets. Encoding are obtained by jointly  #
#         # processing node and time positional encoding.                       #

#         # Build (node, timestamp) encoding
#         q = self.u_enc(u, node_index=node_index)
#         # Condition value on key
#         h = self.h_enc(x) + q

#         # ENCODER #############################################################
#         # Obtain representations h^i_t for every (i, t) node-step pair by     #
#         # only taking into account valid data in representation set.          #

#         # Replace H in missing entries with queries Q
#         h = torch.where(mask.bool(), h, q)
#         # Normalize features
#         h = self.h_norm(h)

#         imputations = []

#         for l in range(self.n_layers):
#             if l == self.eta:
#                 # Condition H on two different embeddings to distinguish
#                 # valid values from masked ones
#                 valid = self.valid_emb(token_index=node_index)
#                 masked = self.mask_emb(token_index=node_index)
#                 h = torch.where(mask.bool(), h + valid, h + masked)
#             # Masked Temporal GAT for encoding representation
#             h = h + self.x_skip[l](x) * mask  # skip connection for valid x
#             h = self.encoder[l](h, edge_index, mask=mask)
#             # Read from H to get imputations
#             target_readout = self.readout[l](h[..., target_nodes, :])
#             imputations.append(target_readout)

#         # Get final layer imputations
#         x_hat = imputations.pop(-1)

#         return x_hat, imputations

#     @staticmethod
#     def add_model_specific_args(parser):
#         parser.opt_list('--hidden-size', type=int, tunable=True, default=32,
#                         options=[32, 64, 128, 256])
#         parser.add_argument('--u-size', type=int, default=None)
#         parser.add_argument('--output-size', type=int, default=None)
#         parser.add_argument('--temporal-self-attention', type=bool,
#                             default=True)
#         parser.add_argument('--reweight', type=str, default='softmax')
#         parser.add_argument('--n-layers', type=int, default=4)
#         parser.add_argument('--eta', type=int, default=3)
#         parser.add_argument('--message-layers', type=int, default=1)
#         return parser