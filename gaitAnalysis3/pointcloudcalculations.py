from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple, Union
import numpy

# Configuration constants
TOTAL_MASS_GRAMS = 1.0  # Total mass of object in grams
OBJECT_LENGTH_CM = 3.6  # Length along x-axis in centimeters


def extract_obj_vertices(
	file_path: str,
	*,
	as_numpy: bool = False,
) -> Union[List[Tuple[float, float, float]], "numpy.ndarray"]:
	"""Extract vertex data from a Wavefront .obj file.

	Parameters
	----------
	file_path:
		Path to the .obj file.
	as_numpy:
		If True, returns a NumPy array of shape (N, 3).

	Returns
	-------
	List[Tuple[float, float, float]] or numpy.ndarray
		Vertex positions as (x, y, z).
	"""
	vertices: List[Tuple[float, float, float]] = []

	with open(file_path, "r", encoding="utf-8", errors="ignore") as handle:
		for raw_line in handle:
			line = raw_line.strip()
			if not line or not line.startswith("v "):
				continue

			parts = line.split()
			if len(parts) < 4:
				continue

			try:
				x, y, z = map(float, parts[1:4])
			except ValueError:
				continue

			vertices.append((x, y, z))

	if as_numpy:
		import numpy as np

		return np.asarray(vertices, dtype=float)

	return vertices


def center_of_mass(
	vertices: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
	"""Compute center of mass for equal point masses."""
	count = len(vertices)
	if count == 0:
		raise ValueError("No vertices provided.")

	x_sum = y_sum = z_sum = 0.0
	for x, y, z in vertices:
		x_sum += float(x)
		y_sum += float(y)
		z_sum += float(z)

	inv = 1.0 / count
	return x_sum * inv, y_sum * inv, z_sum * inv


def normalize_vertices(
	vertices: Sequence[Sequence[float]],
	com: Sequence[float],
) -> List[Tuple[float, float, float]]:
	"""Translate vertices so center of mass is at the origin."""
	if len(com) != 3:
		raise ValueError("Center of mass must be a 3D vector.")

	cx, cy, cz = map(float, com)
	return [(float(x) - cx, float(y) - cy, float(z) - cz) for x, y, z in vertices]


def scale_to_centimeters(
	vertices: Sequence[Sequence[float]],
	target_length_cm: float,
) -> List[Tuple[float, float, float]]:
	"""Scale vertices so that the x-axis range equals target_length_cm.

	Parameters
	----------
	vertices:
		Normalized vertices (typically centered at origin).
	target_length_cm:
		Desired length along x-axis in centimeters.

	Returns
	-------
	List[Tuple[float, float, float]]
		Scaled vertices with distances in centimeters.
	"""
	if len(vertices) == 0:
		raise ValueError("No vertices provided.")

	x_vals = [float(x) for x, y, z in vertices]
	x_min, x_max = min(x_vals), max(x_vals)
	x_range = x_max - x_min

	if x_range == 0:
		raise ValueError("All x-coordinates are identical; cannot scale.")

	scale_factor = target_length_cm / x_range
	return [(float(x) * scale_factor, float(y) * scale_factor, float(z) * scale_factor)
	        for x, y, z in vertices]


def moment_of_inertia_z(
	vertices: Sequence[Sequence[float]],
	*,
	total_mass: float = 1.0,
) -> float:
	"""Moment of inertia about Z-axis for equal point masses.

	The total mass is distributed equally among all vertices.
	"""
	if total_mass <= 0:
		raise ValueError("Total mass must be positive.")

	count = len(vertices)
	if count == 0:
		raise ValueError("No vertices provided.")

	mass_per_point = total_mass / count
	return mass_per_point * sum((float(x) ** 2 + float(y) ** 2) for x, y, z in vertices)


def com_fraction_on_x_axis(
	scaled_vertices: Sequence[Sequence[float]],
	object_length_cm: float,
) -> float:
	"""Calculate the center of mass position on x-axis as a fraction of object length.

	Parameters
	----------
	scaled_vertices:
		Vertices already scaled to centimeters.
	object_length_cm:
		Total length of object along x-axis in centimeters.

	Returns
	-------
	float
		Fraction of object length (0 = left end, 0.5 = middle, 1 = right end).
	"""
	if object_length_cm <= 0:
		raise ValueError("Object length must be positive.")

	x_vals = [float(x) for x, y, z in scaled_vertices]
	x_min = min(x_vals)
	com_x = sum(x_vals) / len(x_vals)

	# Distance from left end
	distance_from_left = com_x - x_min
	fraction = distance_from_left / object_length_cm

	return fraction

# main
if __name__ == "__main__":
	obj_file_path = "blender objs/test2 reversed.obj"
	vertices = extract_obj_vertices(obj_file_path)
	print(f"Extracted {len(vertices)} vertices from {obj_file_path}")

	com = center_of_mass(vertices)
	print(f"Center of mass: {com}")

	normalized = normalize_vertices(vertices, com)
	scaled = scale_to_centimeters(normalized, OBJECT_LENGTH_CM)
	
	com_fraction = com_fraction_on_x_axis(scaled, OBJECT_LENGTH_CM)
	inertia_z = moment_of_inertia_z(scaled, total_mass=TOTAL_MASS_GRAMS)
	
	print(f"Total mass: {TOTAL_MASS_GRAMS} g")
	print(f"Object length (x-axis): {OBJECT_LENGTH_CM} cm")
	print(f"Center of mass position (fraction of length): {com_fraction:.4f}")
	print(f"Moment of inertia about Z-axis: {inertia_z} g·cm²")
    

