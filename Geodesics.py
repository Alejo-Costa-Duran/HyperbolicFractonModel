"""
Geodesic calculations for the Poincaré disk model of hyperbolic geometry.

This module implements geodesics (arcs of circles orthogonal to the unit circle)
used in the hyperbolic fracton model. Geodesics are defined by two points
in the Poincaré disk and can be used to determine which points are "inside"
or "outside" relative to the geodesic.
"""

import math as mt
import cmath as cmt
import numpy as np
from typing import List, Tuple


class Geodesics:
    """
    Represents a geodesic in the Poincaré disk model of hyperbolic geometry.
    
    A geodesic in the Poincaré disk is an arc of a circle orthogonal to the
    unit circle. It is defined by two points and can be used to partition
    the disk into two regions: "inside" and "outside".
    
    Attributes
    ----------
    center : complex
        Center of the circle containing the geodesic (in the complex plane).
    radius : float
        Radius squared of the circle (computed as |center|^2 - 1).
    endpoints : List[complex]
        The two points where the geodesic intersects the unit circle.
    distanceToOrigin : float
        Euclidean distance from the origin to the geodesic arc.
    """
    
    def __init__(self, z1: complex, z2: complex):
        """
        Initialize a geodesic passing through two points in the Poincaré disk.
        
        Parameters
        ----------
        z1 : complex
            First point on the geodesic.
        z2 : complex
            Second point on the geodesic.
        
        Notes
        -----
        The geodesic is the unique arc of a circle orthogonal to the unit
        circle that passes through both z1 and z2.
        """
        self.center = self.computeCenter(z1, z2)
        self.radius = abs(self.center)**2 - 1
        self.endpoints = self.generateEndpoints()
        self.distanceToOrigin = self.computeDistance()

    def computeCenter(self, z1: complex, z2: complex) -> complex:
        """
        Compute the center of the circle containing the geodesic.
        
        In the Poincaré disk model, geodesics are arcs of circles orthogonal
        to the unit circle. This method computes the center of such a circle
        given two points on the geodesic.
        
        Parameters
        ----------
        z1 : complex
            First point on the geodesic.
        z2 : complex
            Second point on the geodesic.
        
        Returns
        -------
        complex
            Center of the circle containing the geodesic.
        
        Raises
        ------
        ZeroDivisionError
            If z1 and z2 are collinear with the origin (rare degenerate case).
        """
        denominator = z1.real * z2.imag - z2.real * z1.imag
        if abs(denominator) < 1e-10:
            raise ValueError(
                "Points z1 and z2 are collinear with origin. "
                "Cannot define a unique geodesic."
            )
        
        a = (z1.imag * (abs(z2)**2 + 1) - z2.imag * (abs(z1)**2 + 1)) / denominator
        b = (z2.real * (abs(z1)**2 + 1) - z1.real * (abs(z2)**2 + 1)) / denominator
        return a / 2 + 1j * b / 2
    
    def computeDistance(self) -> float:
        """
        Compute the Euclidean distance from the origin to the geodesic arc.
        
        This is the minimum distance from the origin (0,0) to any point
        on the geodesic arc (not the full circle, but the arc within the
        unit disk).
        
        Returns
        -------
        float
            Minimum Euclidean distance from origin to the geodesic.
        """
        a = 2 * self.center.real
        b = 2 * self.center.imag
        
        # Handle degenerate cases where the circle is axis-aligned
        if abs(b) < 1e-10:  # b == 0 (approximately)
            sqrt_term = mt.sqrt(-1 + a * a / 4)
            return min(
                abs(sqrt_term - a / 2),
                abs(-sqrt_term - a / 2)
            )
        
        if abs(a) < 1e-10:  # a == 0 (approximately)
            sqrt_term = mt.sqrt(-1 + b * b / 4)
            return min(
                abs(sqrt_term - b / 2),
                abs(-sqrt_term - b / 2)
            )
        
        # General case: compute two candidate points and take the minimum distance
        u = mt.sqrt(
            mt.pow(a, 6) + 2 * mt.pow(a, 4) * (b * b - 2) +
            a * a * b * b * (b * b - 4)
        )
        
        denominator = 2 * (a * a + b * b)
        x0 = -(mt.pow(a, 3) + u + a * b * b) / denominator
        y0 = -b * (mt.pow(a, 3) + u + a * b * b) / (2 * a * (a * a + b * b))
        
        x1 = -(mt.pow(a, 3) - u + a * b * b) / denominator
        y1 = -b * (mt.pow(a, 3) - u + a * b * b) / (2 * a * (a * a + b * b))
        
        return min(
            mt.sqrt(x0 * x0 + y0 * y0),
            mt.sqrt(x1 * x1 + y1 * y1)
        )

    def isInside(self, z0: complex) -> int:
        """
        Determine which side of the geodesic a point lies on.
        
        Returns -1 if the point is on the "inside" (negative side) of the
        geodesic, and 1 if it is on the "outside" (positive side).
        
        Parameters
        ----------
        z0 : complex
            Point in the Poincaré disk to test.
        
        Returns
        -------
        int
            -1 if z0 is inside the geodesic, 1 if outside.
        """
        z1 = self.endpoints[0]
        z2 = self.endpoints[1]
        
        # Use cross products to determine orientation
        cross10 = z1.real * z0.imag - z0.real * z1.imag
        cross12 = z1.real * z2.imag - z2.real * z1.imag
        cross20 = z2.real * z0.imag - z0.real * z2.imag
        cross21 = -z1.real * z2.imag + z2.real * z1.imag
        
        is_between = (cross10 * cross12) >= 0 and (cross20 * cross21) >= 0
        is_outer = abs(z0) > self.distanceToOrigin
        
        if is_outer and is_between:
            return -1
        else:
            return 1
        
    def vect_inside(self):
        """
        Create a vectorized version of is_inside for array operations.
        
        Returns
        -------
        function
            Vectorized function that can operate on numpy arrays of complex numbers.
        """
        return np.vectorize(self.isInside)

    def generateEndpoints(self) -> List[complex]:
        """
        Compute the points where the geodesic intersects the unit circle.
        
        Since geodesics are arcs of circles orthogonal to the unit circle,
        they always intersect the unit circle at exactly two points.
        
        Returns
        -------
        List[complex]
            List of two complex numbers representing the intersection points
            with the unit circle.
        """
        a = 2 * self.center.real
        b = 2 * self.center.imag
        
        # Handle axis-aligned cases
        if abs(a) < 1e-10:  # a == 0 (approximately)
            y0 = -2 / b
            x01 = mt.sqrt(1 - 4 / b**2)
            x02 = -mt.sqrt(1 - 4 / b**2)
            return [x01 + 1j * y0, x02 + 1j * y0]
        
        elif abs(b) < 1e-10:  # b == 0 (approximately)
            x0 = -2 / a
            y01 = mt.sqrt(1 - 4 / a**2)
            y02 = -mt.sqrt(1 - 4 / a**2)
            return [x0 + 1j * y01, x0 + 1j * y02]
        
        # General case
        sqrt_term = mt.sqrt(b * b * (a * a + b * b - 4))
        denominator = a * a + b * b
        
        x0 = -(sqrt_term + 2 * a) / denominator
        y0 = (a * sqrt_term - 2 * b * b) / (b * denominator)
        
        x01 = (sqrt_term - 2 * a) / denominator
        y01 = -(a * sqrt_term + 2 * b * b) / (b * denominator)
        
        return [x0 + y0 * 1j, x01 + y01 * 1j]

    def __eq__(self, other: 'Geodesics') -> bool:
        """
        Check if two geodesics are equal (have the same center).
        
        Parameters
        ----------
        other : Geodesics
            Another geodesic to compare with.
        
        Returns
        -------
        bool
            True if the geodesics have the same center (within numerical precision).
        """
        if not isinstance(other, Geodesics):
            return NotImplemented
        return np.abs(self.center - other.center) < 1e-7


