"""
Helper functions for hyperbolic fracton model analysis.

This module provides utility functions for computing geometric properties,
entanglement entropy, and geodesic statistics on hyperbolic lattices.
"""

import numpy as np
import time
from typing import List, Union, TYPE_CHECKING

if TYPE_CHECKING:
    import Model


def is_between(z0: complex, z1: complex, z2: complex) -> bool:
    """
    Check if point z0 lies between points z1 and z2 on the unit circle.
    
    Uses cross products to determine if z0 is on the arc from z1 to z2.
    This is a geometric test based on the orientation of points.
    
    Parameters
    ----------
    z0 : complex
        The point to test.
    z1 : complex
        First endpoint.
    z2 : complex
        Second endpoint.
    
    Returns
    -------
    bool
        True if z0 is between z1 and z2, False otherwise.
    """
    cross10 = z1.real * z0.imag - z0.real * z1.imag
    cross12 = z1.real * z2.imag - z2.real * z1.imag
    cross20 = z2.real * z0.imag - z0.real * z2.imag
    cross21 = -z1.real * z2.imag + z2.real * z1.imag
    is_between_points = (cross10 * cross12) >= 0 and (cross20 * cross21) >= 0
    return is_between_points


def inside_polygons(model: 'Model.FractonModel') -> List[np.ndarray]:
    """
    Compute which border centers are inside each geodesic.
    
    For each geodesic in the model, determines which border centers
    are on the "inside" (negative side) of the geodesic.
    
    Parameters
    ----------
    model : FractonModel
        The fracton model containing geodesics and border centers.
    
    Returns
    -------
    List[np.ndarray]
        List of arrays, one per geodesic, indicating which border centers
        are inside (value -1) or outside (value 1) each geodesic.
    """
    insides_list = []
    for geod in model.geodesicList:
        inside_g = geod.vect_inside()(model.centers[model.border])
        insides_list.append(inside_g)
    return insides_list


def entanglement_entropy(
    model: 'Model.FractonModel',
    black_hole_rad: float,
    freq: int = 1
) -> np.ndarray:
    """
    Compute the entanglement entropy for border wedge configurations.
    
    This function counts how many geodesics cross between adjacent border
    points, which is related to the entanglement entropy of the system.
    Only geodesics further from the origin than black_hole_rad are considered.
    
    Parameters
    ----------
    model : FractonModel
        The fracton model to analyze.
    black_hole_rad : float
        Minimum distance from origin for geodesics to be considered.
    freq : int, optional
        Frequency of progress updates (default: 1, update every iteration).
    
    Returns
    -------
    np.ndarray
        Array of entanglement entropy values for different wedge sizes.
        Normalized by the number of border sites.
    """
    border_centers = model.centers[model.border]
    border_neigh = np.array(border_centers[model.borderNeigh])
    wedges = np.zeros(len(border_centers) - 1)
    valid_geodesics = [
        g for g in model.geodesicList 
        if g.distanceToOrigin > black_hole_rad
    ]
    
    for idx, z1 in enumerate(border_centers):
        if idx % freq == 0:
            start = time.time()
            for idx2, z2 in enumerate(border_neigh[idx, :]):
                for g in valid_geodesics:
                    x = is_between(g.endpoints[0], z1, z2)
                    y = is_between(g.endpoints[1], z1, z2)
                    if (x and not y) or (not x and y):
                        wedges[idx2] += 1
                        wedges[len(wedges) - idx2 - 1] += 1
            end = time.time()
            elapsed = (end - start) * (len(border_centers) / freq - idx / freq) / 60
            print(
                f'Computing entropy. Time remaining: {elapsed:.4f} m'
                + ' ' * 100,
                end='\r'
            )
    
    # Correct double counting at the middle
    wedges[int((len(wedges) - 1) / 2)] = wedges[int((len(wedges) - 1) / 2)] / 2
    return np.array(wedges) / len(model.border)


def geodesics_per_length(model: 'Model.FractonModel') -> np.ndarray:
    """
    Count geodesics by the number of border sites they span.
    
    For each geodesic, counts how many border sites are "inside" it,
    and returns a histogram of geodesics grouped by this count.
    
    Parameters
    ----------
    model : FractonModel
        The fracton model to analyze.
    
    Returns
    -------
    np.ndarray
        Array where index i contains the count of geodesics spanning
        approximately 2*(i+1) border sites.
    """
    corr = np.zeros(len(model.border))
    border_centers = model.centers[model.border]
    
    for g in model.geodesicList:
        func = g.vect_inside()
        nums = func(border_centers)
        # Count how many border sites are "inside" (negative values)
        inside_count = int(-np.sum(nums) + len(border_centers))
        # Convert to index (span width is approximately inside_count/2)
        corr[int(inside_count / 2) - 1] += 1
    
    return corr


# Backward compatibility aliases
isBetween = is_between
insidePolygons = inside_polygons
geodesicsePerLength = geodesics_per_length
