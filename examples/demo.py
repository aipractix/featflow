"""A small embedding shift can reverse a nearest-neighbor decision."""
import numpy as np

angles = np.array([0., 0.02, 0.041, 0.061])
def vectors(theta):
    return np.column_stack((np.cos(theta), np.sin(theta)))


np.savez("demo.npz", reference=vectors(angles),
         candidate=vectors(angles + [0, 0.002, -0.002, 0]),
         labels=["A", "A", "B", "B"])
