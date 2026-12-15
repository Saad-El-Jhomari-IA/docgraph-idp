import numpy as np
from sklearn.neighbors import kneighbors_graph
from graph4nlp.pytorch.data.data import GraphData
from graph4nlp.pytorch.modules.graph_construction.base import StaticGraphConstructionBase

class SpatialGraphConstruction(StaticGraphConstructionBase):
    def __init__(self, k):
        super(SpatialGraphConstruction, self).__init__()
        self.k = k

    def topology(self, raw_text_data):
        """
        raw_text_data est ici la liste des résultats OCR pour une image.
        """
        graph = GraphData()
        num_nodes = len(raw_text_data)
        if num_nodes == 0:
            return None
        
        graph.add_nodes(num_nodes)
        
       
        centroids = []
        for item in raw_text_data:
            points = item['points']
            cx = (points['top_left'][0] + points['bottom_right'][0]) / 2
            cy = (points['top_left'][1] + points['bottom_right'][1]) / 2
            centroids.append([cx, cy])
        
        centroids = np.array(centroids)
        
       
        adj_matrix = kneighbors_graph(centroids, self.k, mode='connectivity', include_self=False)
        
       
        coo_matrix = adj_matrix.tocoo()
        src_nodes = list(coo_matrix.row)
        tgt_nodes = list(coo_matrix.col)
        graph.add_edges(src_nodes, tgt_nodes)
        
        return graph