"""GCS (Graph of Convex Sets) Roadmap for motion planning.

This module implements a roadmap construction for GCS-based motion planning,
where collision-free regions are represented as convex polytopes and their
connectivity is encoded in a graph structure.
"""

from typing import Optional
import multiprocessing as mp

import numpy as np
import networkx as nx
from rtree import index

from ...math.geometry.polytope import Polytope


def _remove_redundant_worker(args):
    """Worker function for parallel redundant hyperplane removal."""
    polytope, tol = args
    return polytope.remove_redundant(tol=tol)


class GCSRoadmap:
    """Graph of Convex Sets roadmap for motion planning.

    A GCSRoadmap represents the connectivity between collision-free convex regions
    in configuration space. The roadmap is built in two stages:

    1. Region graph: Nodes are collision-free polytopes, undirected edges connect overlapping regions
    2. Line graph: Nodes are region overlaps (intersections), directed edges connect overlaps
       that share a common region

    Attributes:
        regions: List of collision-free polytopes
        region_graph: NetworkX Graph (undirected) where nodes are regions, edges are overlaps
        line_graph: NetworkX DiGraph where nodes are overlaps, directed edges share regions
    """

    def __init__(self, regions: list[Polytope], remove_redundant: bool = True,
                 redundant_tol: float = 1e-8, num_workers: Optional[int] = None):
        """Initialize GCS roadmap from collision-free regions.

        Args:
            regions: List of collision-free polytopes representing safe regions
            remove_redundant: If True, remove redundant hyperplanes from intersection polytopes
            redundant_tol: Tolerance for redundant hyperplane removal
            num_workers: Number of worker processes for parallel redundant removal
        """
        if not regions:
            raise ValueError("regions list cannot be empty")

        if not all(isinstance(r, Polytope) for r in regions):
            raise ValueError("all regions must be Polytope instances")

        # Check all polytopes have same dimension
        n = regions[0].n
        if not all(r.n == n for r in regions):
            raise ValueError("all polytopes must have the same dimension")

        self.regions = regions
        self.dimension = n

        # Compute AABBs
        aabbs = [region.aabb() for region in regions]

        # Build R-tree
        p = index.Property()
        p.dimension = self.dimension
        rtree = index.Index(properties=p)
        for i, aabb in enumerate(aabbs):
            bounds = tuple(aabb[:, 0]) + tuple(aabb[:, 1])
            rtree.insert(i, bounds)

        # Build region graph as undirected to avoid duplicate line graph nodes
        self.region_graph = nx.Graph()
        for i, region in enumerate(regions):
            self.region_graph.add_node(i, region=region)

        # Check pairwise overlaps (only i < j to avoid duplicates)
        for i in range(len(regions)):
            aabb_i = aabbs[i]
            bounds_i = tuple(aabb_i[:, 0]) + tuple(aabb_i[:, 1])
            candidates = list(rtree.intersection(bounds_i))

            for j in candidates:
                if j <= i:
                    continue

                aabb_j = aabbs[j]

                # Check AABB intersection
                intersects = True
                for d in range(self.dimension):
                    if aabb_i[d, 1] < aabb_j[d, 0] or aabb_j[d, 1] < aabb_i[d, 0]:
                        intersects = False
                        break

                if not intersects:
                    continue

                # Check polytope intersection
                intersection = regions[i].intersect(regions[j])
                if not intersection.empty():
                    # Add undirected edge for overlapping regions
                    self.region_graph.add_edge(i, j)

        # Build line graph from undirected region graph, then convert to DiGraph
        line_graph_undirected = nx.line_graph(self.region_graph)
        self.line_graph = line_graph_undirected.to_directed()

        # Compute intersection polytopes for each edge in region graph
        # Region graph is undirected, so each edge appears once
        intersection_polytopes = {}
        for edge in self.region_graph.edges():
            i, j = edge
            intersection = regions[i].intersect(regions[j])
            # Store with canonical ordering (i, j) where i < j
            canonical_edge = (min(i, j), max(i, j))
            intersection_polytopes[canonical_edge] = intersection

        # Optionally remove redundant hyperplanes in parallel
        if remove_redundant and intersection_polytopes:
            if num_workers is None:
                num_workers = mp.cpu_count()

            # Process each edge's polytope
            edges = list(intersection_polytopes.keys())
            polytopes = list(intersection_polytopes.values())
            args = [(p, redundant_tol) for p in polytopes]

            with mp.Pool(processes=num_workers) as pool:
                reduced_polytopes = pool.map(_remove_redundant_worker, args)

            # Update with reduced polytopes
            for edge, reduced in zip(edges, reduced_polytopes):
                intersection_polytopes[edge] = reduced

        # Add intersection polytopes as node attributes in line graph
        # Line graph nodes are edges from region graph, stored with canonical ordering
        for node in self.line_graph.nodes():
            canonical_node = (min(node), max(node))
            self.line_graph.nodes[node]['region'] = intersection_polytopes[canonical_node]

        # Add original regions as edge attributes
        for edge in self.line_graph.edges():
            node1, node2 = edge
            common_regions = set(node1) & set(node2)
            if not common_regions:
                raise ValueError(f"Line graph edge {edge} has no common region between nodes")
            common_idx = common_regions.pop()
            self.line_graph.edges[edge]['region'] = self.regions[common_idx]
