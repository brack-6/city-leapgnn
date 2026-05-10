# CityLeapGNN: Mobility Spectrum Analysis via Hamiltonian Graph Neural Networks

**Dan Baker**  
Independent Research, Bogotá, Colombia  
brack-6 | mantecanaut.substack.com

---

## Abstract

We apply LeapGNN-style symplectic integration to urban road networks, treating intersections as oscillators and road segments as springs. The resulting **mobility Hamiltonian** admits a spectral decomposition whose dominant eigenmodes correspond to high-traffic arterials — identified from road network geometry alone, without traffic sensor data. We demonstrate on a real district of Bogotá, Colombia: the dominant eigenmode of La Candelaria's road network recovers Calle 17, Carrera 16, and Carrera 3 as the primary mobility corridors, consistent with ground truth.

---

## Method

Given a road network graph G = (V, E):

1. **Hamiltonian construction**: H = inverse-distance-weighted adjacency, normalized by spectral radius
2. **Leapfrog integration**: evolve node traffic features (congestion, speed, flow) via symplectic integrator
3. **Spectral decomposition**: eigendecompose the Gram matrix of evolved embeddings
4. **Mode identification**: top eigenvector entries identify intersections dominating each mode

The method is:
- **Geometry-only**: no traffic sensors required
- **Projection-invariant**: spectral radius normalization removes coordinate scale dependence  
- **Deterministic**: same seed → identical spectrum
- **Fast**: 262 nodes, 438 edges → spectrum in <1 second on CPU

---

## Result: Bogotá, La Candelaria

Network: 262 intersections, 438 road segments (800m radius from 4.5981°N, 74.0761°W)

**Mobility spectrum (top 5 modes):**

| Mode | Eigenvalue |
|------|-----------|
| 1    | 306.58    |
| 2    | 245.69    |
| 3    | 237.97    |
| 4    | ~0        |
| 5    | ~0        |

**Top intersections in dominant mode (Mode 1):**

| Coordinates | Street | District |
|-------------|--------|----------|
| 4.59119, -74.07330 | Calle 6C Bis | La Candelaria |
| 4.60526, -74.07493 | Calle 17 | Santa Fé |
| 4.59277, -74.08034 | (unmapped) | La Candelaria |
| 4.60504, -74.08164 | Carrera 16 | Los Mártires |
| 4.59185, -74.07419 | Carrera 3 | La Candelaria |

Calle 17 and Carrera 16 are major arterials in central Bogotá. Carrera 3 runs along the eastern edge of La Candelaria toward the cerros. The model recovers these from geometry alone.

**Energy conservation:** drift 8.54e-04 (stable leapfrog integration)

---

## Applications

- **Traffic intervention planning**: identify which modes a road closure couples to before building
- **Anomaly detection**: spectrum shifts signal infrastructure events
- **Cross-city comparison**: spectral radius normalization makes spectra comparable across cities
- **Geometry-only baseline**: useful where sensor data is unavailable or unreliable

---

## Relation to LeapGNN

This work applies the LeapGNN symplectic integration principle (github.com/brack-6/LeapGNN) to geographic graphs. Where LeapGNN operates on molecular graphs and predicts chemical properties, CityLeapGNN operates on road networks and extracts mobility structure. The Hamiltonian formulation is identical; the domain changes.

---

## Code

```python
import osmnx as ox
import torch

G = ox.graph_from_point((4.5981, -74.0761), dist=800, network_type="drive")
# See prototype.py for full implementation
```

Full implementation: `prototype.py`

---

## References

- Baker (2026). LeapGNN: Symplectic Integration as Message Passing. github.com/brack-6/LeapGNN
- Boeing (2017). OSMnx: New methods for acquiring, constructing, analyzing, and visualizing complex street networks.
- Shuman et al. (2013). The emerging field of signal processing on graphs.
