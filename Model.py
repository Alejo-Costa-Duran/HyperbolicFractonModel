"""
Hyperbolic Fracton Model implementation.

This module implements the FractonModel class for studying fracton models
on hyperbolic lattices. It manages the lattice structure, spin configurations,
geodesics, and provides methods for analysis and visualization.
"""

import Geodesics as gd
import hypertiling as ht
import matplotlib.pyplot as plt
import cmath as cmt
import itertools
import numpy as np
import more_itertools as mit
from typing import List, Optional, Tuple, Union
import matplotlib.figure
import matplotlib.axes


class FractonModel:
    """
    Hyperbolic Fracton Model class.
    
    Represents a fracton model defined on a hyperbolic lattice in the Poincaré
    disk. Manages the lattice structure, bulk and border sites, geodesics,
    spin configurations, and provides methods for correlation analysis and
    visualization.
    
    Attributes
    ----------
    lattice : HyperbolicTiling
        The underlying hyperbolic tiling.
    bulk : List[int]
        Indices of bulk (interior) sites.
    border : List[int]
        Indices of border sites, sorted by phase.
    borderPhases : List[float]
        Phases of border sites (for sorting).
    geodesicList : List[Geodesics]
        List of all geodesics in the system.
    spins : np.ndarray
        Spin configuration (1 or -1 for each site).
    borderNeigh : np.ndarray
        Neighbor indices for border sites.
    centers : np.ndarray
        Center coordinates of all polygons.
    """
    
    def __init__(
        self,
        p: int,
        q: int,
        nlayers: int,
        kernel: Optional[complex] = None
    ):
        """
        Initialize a hyperbolic fracton model.
        
        Parameters
        ----------
        p : int
            Number of sides per polygon.
        q : int
            Coordination number (number of polygons meeting at each vertex).
        nlayers : int
            Number of layers in the hyperbolic tiling.
        kernel : complex, optional
            Optional kernel parameter for the tiling.
        
        Raises
        ------
        ValueError
            If the parameters do not satisfy the hyperbolic condition
            (p-2)*(q-2) > 4.
        """
        # Check hyperbolic condition
        if (p - 2) * (q - 2) <= 4:
            raise ValueError(
                f"Invalid parameters: (p-2)*(q-2) = {(p-2)*(q-2)} <= 4. "
                f"For hyperbolic tilings, we need (p-2)*(q-2) > 4."
            )
        
        # Initialize lattice
        if kernel is None:
            self.lattice = ht.HyperbolicTiling(p, q, nlayers)
            self.bulk = [
                index for index in range(len(self.lattice))
                if self.lattice.get_layer(index) != nlayers
            ]
            self.border = [
                index for index in range(len(self.lattice))
                if self.lattice.get_layer(index) == nlayers
            ]
        else:
            self.lattice = ht.HyperbolicTiling(p, q, nlayers, kernel=kernel)
            self.bulk = [
                index for index in range(len(self.lattice))
                if self.lattice.get_layer(index) != (nlayers - 1)
            ]
            self.border = [
                index for index in range(len(self.lattice))
                if self.lattice.get_layer(index) == (nlayers - 1)
            ]
        
        # Sort border by phase (angular position)
        self.borderPhases = [
            cmt.phase(self.lattice.get_center(i)) for i in self.border
        ]
        self.borderPhases, self.border = mit.sort_together(
            [self.borderPhases, self.border]
        )
        self.border = list(self.border)
        
        # Compute geodesics
        self.geodesicList = self.getGeodesics()
        
        # Initialize spins (all up)
        self.spins = np.ones(len(self.lattice), dtype=int)
        
        # Compute border neighbor indices
        indices = np.arange(len(self.border))
        max_neighbors = int(len(self.border) / 2)
        self.borderNeigh = (
            indices[:, None] + np.arange(1, max_neighbors + 1)
        ) % len(self.border)
        
        # Store all polygon centers
        self.centers = np.array([
            self.lattice.get_center(idx)
            for idx in range(len(self.lattice))
        ])
        
        # Interactions can be computed if needed (currently commented out)
        # self.interactions, self.linksList = self.getInteractionMatrix()
        
    def getBorderCorrelations(self) -> np.ndarray:
        """
        Compute border spin correlations averaged over the border.
        
        Calculates the correlation function for border spins as a function
        of distance along the border.
        
        Returns
        -------
        np.ndarray
            Array of correlation values for different distances.
            Length is len(border)/2.
        """
        border_spins = self.spins[self.border]
        e_array = (
            border_spins *
            border_spins[np.array(self.borderNeigh)[:, 0]]
        )
        return np.sum(
            e_array[self.borderNeigh] * e_array[:, None],
            axis=0
        )
    
    def getBorderCorrelationsEachSpin(self) -> np.ndarray:
        """
        Compute border spin correlations for each individual spin.
        
        Returns
        -------
        np.ndarray
            Correlation matrix of shape (len(border), len(border)/2).
            Element [i, j] gives the correlation between border spin i
            and its j-th neighbor.
        """
        border_spins = self.spins[self.border]
        return (
            border_spins[self.borderNeigh] *
            border_spins[:, None]
        )

    def decorrelate(self, n_decorr: int) -> None:
        """
        Apply decorrelation steps by randomly flipping spins.
        
        Chooses a random geodesic and a random side (inside/outside),
        then flips all spins on that side. This is used to sample
        the ground state manifold.
        
        Parameters
        ----------
        n_decorr : int
            Number of decorrelation steps to perform.
        """
        for _ in range(n_decorr):
            geod = np.random.choice(self.geodesicList)
            inner = np.random.randint(2) * 2 - 1  # Randomly choose -1 or 1
            inside_values = geod.vect_inside()(self.centers)
            self.spins = self.spins * inner * inside_values
    
    def hamiltonian(self) -> float:
        """
        Compute the energy of the current spin configuration.
        
        Note: This method requires interactions to be computed first
        by calling getInteractionMatrix().
        
        Returns
        -------
        float
            The energy of the spin configuration.
        
        Raises
        ------
        AttributeError
            If interactions have not been computed.
        """
        if not hasattr(self, 'interactions') or self.interactions is None:
            raise AttributeError(
                "Interactions not computed. Call getInteractionMatrix() first."
            )
        energy = 0
        for interaction in self.interactions:
            product = 1
            for site_index in interaction:
                product *= self.spins[site_index]
            energy += product
        return -energy
    
    def getInteractionMatrix(self) -> Tuple[List[List[int]], List[List[int]]]:
        """
        Compute the interaction matrix for the Hamiltonian.
        
        Identifies vertices where multiple polygons meet and groups
        the polygons that share each vertex.
        
        Returns
        -------
        Tuple[List[List[int]], List[List[int]]]
            A tuple containing:
            - int_list: List of interaction groups (each group contains
              polygon indices that share a vertex).
            - linksList: For each polygon, lists the interaction groups
              it participates in.
        """
        vertex_list = []
        int_list = []
        
        # Find all unique vertices and the polygons sharing each vertex
        for pol in self.bulk:
            vertices = self.lattice.get_vertices(pol)
            for vertex in vertices:
                # Check if this vertex is already in the list
                add_vertex = True
                for existing_vertex in vertex_list:
                    if cmt.isclose(vertex, existing_vertex):
                        add_vertex = False
                        break
                
                if add_vertex:
                    vertex_list.append(vertex)
                    # Find all polygons that share this vertex
                    polygons_sharing_vertex = []
                    for pol_idx in range(len(self.lattice)):
                        poly_vertices = self.lattice.get_vertices(pol_idx)
                        for v in poly_vertices:
                            if cmt.isclose(v, vertex):
                                polygons_sharing_vertex.append(pol_idx)
                                break
                    int_list.append(polygons_sharing_vertex)
        
        # Build linksList: for each polygon, list its interactions
        links_list = []
        for polygon_idx in range(len(self.lattice)):
            links = []
            for interaction_idx, interaction_group in enumerate(int_list):
                if polygon_idx in interaction_group:
                    links.append(interaction_idx)
            links_list.append(links)
        
        return int_list, links_list

    def getGeodesics(self) -> List[gd.Geodesics]:
        """
        Generate all unique geodesics from polygon edges.
        
        Creates geodesics from the edges of all bulk polygons,
        ensuring each geodesic appears only once.
        
        Returns
        -------
        List[Geodesics]
            List of all unique geodesics in the system.
        """
        geodesic_list = []
        for pol_index in self.bulk:
            vertices = self.lattice.get_vertices(pol_index)
            for vertex_idx in range(self.lattice.p):
                vertex1 = vertices[vertex_idx]
                vertex2 = vertices[(vertex_idx + 1) % self.lattice.p]
                g_new = gd.Geodesics(vertex1, vertex2)
                
                # Check if this geodesic already exists
                add_geodesic = True
                for existing_geod in geodesic_list:
                    if existing_geod == g_new:
                        add_geodesic = False
                        break
                
                if add_geodesic:
                    geodesic_list.append(g_new)
        
        return geodesic_list

    def quick_plot(
        self,
        unitcircle: bool = False,
        fig: Optional[matplotlib.figure.Figure] = None,
        ax: Optional[matplotlib.axes.Axes] = None,
        dpi: int = 150,
        colors: Optional[Union[str, List[str]]] = None
    ) -> Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
        """
        Create a quick visualization of the hyperbolic lattice.
        
        Parameters
        ----------
        unitcircle : bool, optional
            Whether to draw the unit circle boundary (default: False).
        fig : matplotlib.figure.Figure, optional
            Figure to plot on. If None, creates a new figure.
        ax : matplotlib.axes.Axes, optional
            Axes to plot on. If None, creates new axes.
        dpi : int, optional
            Resolution of the figure (default: 150).
        colors : str or List[str], optional
            Color specification. Options:
            - None: All polygons white (default).
            - "spins": Color by spin configuration (up=blue, down=red).
            - List of colors: One color per polygon.
        
        Returns
        -------
        Tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
            The figure and axes used for plotting.
        """
        # Handle color specification
        if colors is None:
            colors = ['w' for _ in range(len(self.lattice))]
        elif isinstance(colors, str) and colors == 'spins':
            colors = []
            for index in range(len(self.lattice)):
                if self.spins[index] == 1:
                    colors.append('paleturquoise')
                elif self.spins[index] == -1:
                    colors.append('crimson')
                else:
                    colors.append('w')
        elif isinstance(colors, list):
            if len(colors) == 1:
                # Single color: apply to all polygons
                fill_color = colors[0]
                colors = [fill_color for _ in range(len(self.lattice))]
            elif len(colors) != len(self.lattice):
                raise ValueError(
                    f"Number of colors ({len(colors)}) must match "
                    f"number of polygons ({len(self.lattice)})"
                )
        
        # Create figure and axes if not provided
        if fig is None and ax is None:
            fig, ax = plt.subplots(figsize=(6, 5), dpi=dpi)
            ax.set_xlim([-1, 1])
            ax.set_ylim([-1, 1])
            ax.set_aspect('equal')
            ax.axis('off')
        
        # Add unit circle if requested
        if unitcircle:
            circle = plt.Circle((0, 0), 1, fill=False, color='black')
            ax.add_patch(circle)
        
        # Prepare polygon vertices for plotting
        x, y = [], []
        for i in range(len(self.lattice)):
            vertices = self.lattice.get_vertices(i)
            vertices_closed = np.append(vertices, vertices[0])  # Close the polygon
            x.extend(vertices_closed.real)
            x.append(None)  # Separator between polygons
            y.extend(vertices_closed.imag)
            y.append(None)
        
        # Group vertices into polygons
        polygons = [
            list(group) for key, group in itertools.groupby(
                zip(x, y), lambda point: point[0] is None
            ) if not key
        ]
        
        # Draw polygons
        for i, polygon in enumerate(polygons):
            x_coords, y_coords = zip(*polygon)
            ax.fill(x_coords, y_coords, color=colors[i], edgecolor='k')
        
        return fig, ax
