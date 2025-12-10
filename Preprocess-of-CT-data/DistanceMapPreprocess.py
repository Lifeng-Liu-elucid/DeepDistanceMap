import os
import time
import shutil
import numpy as np
import SimpleITK as sitk
import scipy.ndimage as ndimage
from utils import *
import warnings
warnings.simplefilter("ignore")

def saved_preprocessed(savedImg, origin, direction, xyz_thickness, saved_name):
	"""
	Save preprocessed image/distance map as NIfTI file
	"""
	newImg = sitk.GetImageFromArray(savedImg)
	newImg.SetOrigin(origin)
	newImg.SetDirection(direction)
	newImg.SetSpacing((xyz_thickness[0], xyz_thickness[1], xyz_thickness[2]))
	sitk.WriteImage(newImg, saved_name)


def saved_preprocessed_npy(savedImg, saved_name):
	"""
	Save preprocessed distance map as numpy file
	"""
	np.save(saved_name, savedImg)


def generate_subimage_distancemap(seg_array, map_array, stridez, stridex, stridey, blockz, blockx, blocky,
								  saved_idx, origin, direction, xyz_thickness, savedseg_path, savedmap_path,
								  saved_prefix, save_as_npy=True):
	"""
	Generate sub-images (blocks) from segmentation and distance map arrays.
	Only saves blocks that contain foreground segmentation.

	Args:
		seg_array: segmentation array (used to determine which blocks to save)
		map_array: distance map array
		stridez, stridex, stridey: stride for each dimension
		blockz, blockx, blocky: block size for each dimension
		saved_idx: starting index for saved files
		origin, direction, xyz_thickness: metadata for NIfTI files
		savedseg_path: path to save segmentation blocks
		savedmap_path: path to save distance map blocks
		saved_prefix: prefix for saved files (e.g., 'volume-0')
		save_as_npy: if True, save distance maps as .npy; if False, save as .nii

	Returns:
		updated saved_idx
	"""
	print(" block size:", blockz, blockx, blocky)
	print(" stride:", stridez, stridex, stridey)

	num_z = (seg_array.shape[0] - blockz) // stridez + 1
	num_x = (seg_array.shape[1] - blockx) // stridex + 1
	num_y = (seg_array.shape[2] - blocky) // stridey + 1
	print('number of blocks: num_z', num_z)
	print('number of blocks: num_x', num_x)
	print('number of blocks: num_y', num_y)
	print('number of blocks:', num_z * num_x * num_y)	

	idx = 0

	savedseg_path = os.path.join(savedseg_path, saved_prefix.replace('volume', 'segmentation'))
	savedmap_path = os.path.join(savedmap_path, saved_prefix.replace('volume', 'segmentation'))

	if os.path.exists(savedseg_path) | os.path.exists(savedmap_path):
		if os.path.exists(savedseg_path):
			shutil.rmtree(savedseg_path)
		if os.path.exists(savedmap_path):
			shutil.rmtree(savedmap_path)
	os.mkdir(savedseg_path)
	os.mkdir(savedmap_path)

	for z in range(num_z):
		for x in range(num_x):
			for y in range(num_y):
				seg_block = seg_array[z*stridez:z*stridez+blockz, x*stridex:x*stridex+blockx, y*stridey:y*stridey+blocky]
				if seg_block.any():
					map_block = map_array[z*stridez:z*stridez+blockz, x*stridex:x*stridex+blockx, y*stridey:y*stridey+blocky]

					saved_segname = os.path.join(savedseg_path, str(idx) + '.nii')

					if save_as_npy:
						saved_mapname = os.path.join(savedmap_path, str(idx) + '.npy')
						saved_preprocessed(seg_block, origin, direction, xyz_thickness, saved_segname)
						saved_preprocessed_npy(map_block, saved_mapname)
					else:
						saved_mapname = os.path.join(savedmap_path, str(idx) + '.nii')
						saved_preprocessed(seg_block, origin, direction, xyz_thickness, saved_segname)
						saved_preprocessed(map_block, origin, direction, xyz_thickness, saved_mapname)

					idx = idx + 1
	return saved_idx + idx


def preprocess_distancemap(blockzxy, config):
	"""
	Preprocess distance map files in the same way as segmentation preprocessing in CTpreprocess.py

	Processing steps:
	1. Read distance map file
	2. Spacing interpolation (resampling to target spacing)
	3. Convert distance map to binary segmentation mask
	4. Crop to effective range (based on converted mask)
	5. Generate sub-images (fixed-size blocks)
	6. Save preprocessed distance maps and converted masks

	Args:
		blockzxy: block size [z, x, y] for sub-image generation
		config: configuration dictionary with paths and parameters
	"""
	# Clear saved directories
	if os.path.exists(config['savedseg_path']) is True:
		shutil.rmtree(config['savedseg_path'])
	os.makedirs(config['savedseg_path'])
	if os.path.exists(config['savedmap_path']) is True:
		shutil.rmtree(config['savedmap_path'])
	os.makedirs(config['savedmap_path'])

	for i in range(config['num_file']):
		saved_prefix = 'volume-' + str(i)

		# Read distance map file
		if config['input_map_format'] == 'nrrd':
			# find the distance map file based on the name pattern
			namePattern = 'distancemap-' + str(i) + '.nrrd'
			# Find files including namePattern in the directory
			files = [f for f in os.listdir(config['map_path']) if namePattern in f]
			if not files:
				print(f"No files including '{namePattern}' found in {config['map_path']}. Skipping.")
				continue
			# Use the first matching file
			map_file_path = os.path.join(config['map_path'], files[0])
			map_file = sitk.ReadImage(map_file_path, sitk.sitkFloat32)
			
			origin = map_file.GetOrigin()
			direction = map_file.GetDirection()
			original_spacing = map_file.GetSpacing()
			map_array = sitk.GetArrayFromImage(map_file)
		elif config['input_map_format'] == 'npy':
			map_array = np.load(os.path.join(config['map_path'], 'distancemap-' + str(i) + '.npy'))
			# For npy files, we need to provide default metadata or read from separate file
			# Assuming default metadata if not available
			origin = (0.0, 0.0, 0.0)
			direction = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
			original_spacing = config.get('original_spacing', (1.0, 1.0, 1.0))
		else:
			raise ValueError("input_map_format must be 'nrrd' or 'npy'")

		print('-------', 'distancemap-' + str(i), '-------')
		print('original space', np.array(original_spacing))
		print('original shape', map_array.shape)

		# Step 1: Spacing interpolation
		# For distance map: use order=1 (bilinear) or order=3 (cubic) for smooth interpolation
		# order=1 is recommended for distance maps to maintain smoothness
		zoom_factors = (original_spacing[-1] / config['xyz_thickness'][-1],
						original_spacing[1] / config['xyz_thickness'][1],
						original_spacing[0] / config['xyz_thickness'][0])

		map_array = ndimage.zoom(map_array, zoom_factors, order=config.get('map_interpolation_order', 1))

		print('new space', config['xyz_thickness'])
		print('zoomed shape:', map_array.shape)
		print('map min/max:', map_array.min(), '/', map_array.max())

		# Step 2: Convert distance map to binary segmentation mask
		# Threshold: distance map > threshold means foreground
		seg_array = (map_array < config.get('distance_threshold', 0.0)).astype(np.float32)
		print('converted seg unique:', np.unique(seg_array))

		# Step 3: Get mask effective range (start position:end position)
		# Crop based on converted segmentation mask to focus on region of interest
		z = np.any(seg_array, axis=(1, 2))

		if not z.any():
			print('No foreground found in converted mask! Skipping this file.')
			continue

		start_slice, end_slice = np.where(z)[0][[0, -1]]

		if start_slice - config['expand_slice'] < 0:
			start_slice = 0
		else:
			start_slice -= config['expand_slice']

		if end_slice + config['expand_slice'] >= seg_array.shape[0]:
			end_slice = seg_array.shape[0] - 1
		else:
			end_slice += config['expand_slice']

		seg_array = seg_array[start_slice:end_slice + 1, :, :]
		map_array = map_array[start_slice:end_slice + 1, :, :]
		print('effective shape:', seg_array.shape, ',', map_array.shape)

		# Step 3 & 4: Generate sub-images and save
		if seg_array.shape[0] < blockzxy[0]:
			print('generate no subimage !')
		else:
			config['saved_idx'] = generate_subimage_distancemap(
				seg_array, map_array,
				config['stridezxy'][0], config['stridezxy'][1], config['stridezxy'][2],
				blockzxy[0], blockzxy[1], blockzxy[2],
				config['saved_idx'], origin, direction, config['xyz_thickness'],
				config['savedseg_path'], config['savedmap_path'], saved_prefix,
				save_as_npy=config.get('save_map_as_npy', True)
			)
		print('total saved:', config['saved_idx'])


if __name__ == '__main__':
	start_time = time.time()
	logfile = './printLog_distancemap'
	if os.path.isfile(logfile):
		os.remove(logfile)
	sys.stdout = Logger(logfile)  # see utils.py

	##########hyperparameters##########
	blockzxy = [64, 256, 256]
	config = {
		'map_path': "/home/lifengliu/deepDMData/distanceMapData",  # path to distance map files
		'savedseg_path': "/home/lifengliu/deepDMData/Preprocessed_DistanceMap_S5/seg",  # output path for converted masks
		'savedmap_path': "/home/lifengliu/deepDMData/Preprocessed_DistanceMap_S5/map",  # output path for distance maps
		'num_file': 92,
		'input_map_format': 'nrrd',  # 'nii' or 'npy' - format of input distance map files
		'save_map_as_npy': False,  # if True, save distance maps as .npy; if False, save as .nii
		'map_interpolation_order': 1,  # interpolation order for distance maps: 0=nearest, 1=bilinear, 3=cubic
		'distance_threshold': 0.0,  # threshold to convert distance map to binary mask (map > threshold = foreground)
		'original_spacing': (1.0, 1.0, 1.0),  # original spacing if reading .npy files (required for zoom calculation)
		'stridezxy': [blockzxy[0] // 5, blockzxy[1] // 5, blockzxy[2] // 5],
		'expand_slice': 10,
		'xyz_thickness': [0.3, 0.3, 0.3],
		'saved_idx': 0
	}
	##########end hyperparameters#######

	print('Preprocessing configuration:')
	print('Block size:', blockzxy)
	print('Stride:', config['stridezxy'])
	print('Target spacing:', config['xyz_thickness'])
	print('Original spacing (for .npy):', config['original_spacing'])
	print('Input distance map format:', config['input_map_format'])
	print('Save distance map format:', 'npy' if config['save_map_as_npy'] else 'nii')
	print('Distance map interpolation order:', config['map_interpolation_order'])
	print('Distance threshold (for mask conversion):', config['distance_threshold'])
	print('Expand slices:', config['expand_slice'])
	print('Number of files:', config['num_file'])
	print('Distance map path:', config['map_path'])
	print('Output mask path (converted from distance map):', config['savedseg_path'])
	print('Output distance map path:', config['savedmap_path'])
	print()

	preprocess_distancemap(blockzxy, config)

	print('Time {:.3f} min'.format((time.time() - start_time) / 60))
	print(time.strftime('%Y/%m/%d-%H:%M:%S', time.localtime()))
