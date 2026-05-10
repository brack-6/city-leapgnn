import osmnx as ox
import torch

def build_mobility_hamiltonian(G):
    nodes = list(G.nodes())
    node_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    pos = torch.tensor([
        [G.nodes[n]['x'], G.nodes[n]['y'], 0.0] for n in nodes
    ], dtype=torch.float)
    edges_src, edges_dst = [], []
    for u, v in G.edges():
        if u in node_idx and v in node_idx:
            edges_src.append(node_idx[u]); edges_dst.append(node_idx[v])
            edges_src.append(node_idx[v]); edges_dst.append(node_idx[u])
    edge_index = torch.tensor([edges_src, edges_dst], dtype=torch.long)
    src, dst = edge_index
    dists = (pos[src] - pos[dst]).norm(dim=1)
    inv_dist = 1.0 / (dists + 1e-6)
    H = torch.zeros(n_nodes, n_nodes)
    for i, (s, d) in enumerate(zip(src.tolist(), dst.tolist())):
        H[s, d] = inv_dist[i]
    H = (H + H.T) / 2
    H = H / torch.linalg.eigvalsh(H).abs().max()
    return H, pos, nodes, edge_index

def leapfrog(q, p, H, steps=10, dt=0.05):
    for _ in range(steps):
        p = p - 0.5 * dt * torch.mm(H, q)
        q = q + dt * torch.mm(H, p)
        p = p - 0.5 * dt * torch.mm(H, q)
    return q, p

def mobility_spectrum(G, seed=42, top_k=5):
    H, pos, nodes, _ = build_mobility_hamiltonian(G)
    n_nodes = len(nodes)
    torch.manual_seed(seed)
    traffic = torch.randn(n_nodes, 3)
    q, p = leapfrog(traffic, torch.zeros_like(traffic), H)
    gram = q @ q.T + 1e-4 * torch.eye(n_nodes)
    eigenvalues, eigvecs = torch.linalg.eigh(gram)
    top_mode = eigvecs[:, -1].abs()
    top_idx = top_mode.topk(top_k).indices.tolist()
    return eigenvalues, [(G.nodes[nodes[i]]['y'], G.nodes[nodes[i]]['x']) for i in top_idx]

if __name__ == '__main__':
    print("Fetching Bogotá road network...")
    G = ox.graph_from_point((4.5981, -74.0761), dist=800, network_type="drive")
    print(f"Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
    eigenvalues, top_coords = mobility_spectrum(G)
    print("\nTop 5 modes:", eigenvalues[-5:].flip(0).tolist())
    print("\nDominant mode intersections:")
    for lat, lon in top_coords:
        print(f"  lat={lat:.5f} lon={lon:.5f}")
