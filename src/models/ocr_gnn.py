import torch
import torch.nn as nn
from graph4nlp.pytorch.data.data import GraphData
from graph4nlp.pytorch.modules.graph_embedding_learning.gcn import GCN
from graph4nlp.pytorch.modules.graph_embedding_learning.gat import GAT
from graph4nlp.pytorch.modules.graph_embedding_learning.graphsage import GraphSAGE
from graph4nlp.pytorch.modules.graph_embedding_learning.ggnn import GGNN


from graph4nlp.pytorch.modules.prediction.classification.node_classification import BiLSTMFeedForwardNN
from graph4nlp.pytorch.modules.prediction.classification.node_classification import FeedForwardNN
from graph4nlp.pytorch.modules.prediction.classification.node_classification import BiLSTMFeedForwardNNLayer
import dgl

class OcrGNN(nn.Module):
    def __init__(self, vocab_size, num_classes, 
                 text_embed_size=256, 
                 geometry_feat_size=4, 
                 gnn_hidden_size=128, 
                 num_gnn_layers=2,
                 graphsage_aggregator='mean', 
                 num_heads=4,
                 classifier_dropout=0.6):
        super(OcrGNN, self).__init__()
        
        
        self.text_embedding = nn.Embedding(vocab_size, text_embed_size, padding_idx=0)
        
        
        input_size = text_embed_size + geometry_feat_size
        
        
        
        assert gnn_hidden_size % num_heads == 0,"gnn_hidden_size doit être divisible par num_heads"
        if num_gnn_layers == 1:
           
            self.gnn_encoder = GAT(
                num_layers=1,
                input_size=input_size,
                hidden_size=gnn_hidden_size // num_heads,
                output_size=gnn_hidden_size // num_heads, 
                heads=num_heads,
                direction_option='bi_sep',
                feat_drop=classifier_dropout,
                attn_drop=classifier_dropout,
                residual=False,
                
            )
          
            gat_output_size = gnn_hidden_size * 2
        else: 
            self.gnn_encoder = GAT(
                num_layers=num_gnn_layers,
                input_size=input_size,
                hidden_size=gnn_hidden_size // num_heads, 
                output_size=gnn_hidden_size, 
                heads=[num_heads] * (num_gnn_layers - 1) + [1],
                direction_option='bi_sep',
                feat_drop=classifier_dropout,
                attn_drop=classifier_dropout,
                residual=False
            )
           
            gat_output_size = gnn_hidden_size * 2


        self.node_classifier = BiLSTMFeedForwardNN(
            input_size=gnn_hidden_size * 2, 
            num_class=num_classes,
            hidden_size=gnn_hidden_size, 
            dropout=classifier_dropout
        )
        
        




    def forward(self, graph):
      
        text_feat = self.text_embedding(graph.node_features['token_id'])
        geo_feat = graph.node_features['geometry_feat']
        graph.node_features['node_feat'] = torch.cat([text_feat, geo_feat], dim=-1)
        
       
        dgl_graph = graph.to_dgl()
       
        dgl_graph_with_loops = dgl.add_self_loop(dgl_graph)
        
       
        temp_graph = GraphData()
        temp_graph.from_dgl(dgl_graph_with_loops)
        
       
        temp_graph.node_features['node_feat'] = graph.node_features['node_feat']
        
       
        processed_graph = self.gnn_encoder(temp_graph)
        
       
        graph.node_features['node_emb'] = processed_graph.node_features['node_emb']
        output_graph = self.node_classifier(graph)
        
        return output_graph