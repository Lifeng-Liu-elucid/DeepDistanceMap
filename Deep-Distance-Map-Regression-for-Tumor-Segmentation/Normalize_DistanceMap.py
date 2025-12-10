import os
import shutil
import time
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy.ndimage.measurements import label
from scipy.ndimage.morphology import generate_binary_structure
import warnings
warnings.simplefilter("ignore")
from utils import *


def map_NormDistanceMap(map_path, saved_path, distance_threshold=0.0, input_format='npy'):
    """
    Normalize distance map values using the same method as seg_NormDistanceMap.
    Normalization: disMap[local] /= localMax for each connected component

    Args:
        map_path: path to input distance map files
        saved_path: path to save normalized distance maps
        distance_threshold: threshold to convert distance map to binary mask for labeling
        input_format: 'npy' or 'nii' - format of input distance map files
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)

    s = generate_binary_structure(3, 3)
    for i in range(131):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        map_prefix_path = os.path.join(map_path, prefix)
        if not os.path.isdir(map_prefix_path):
            continue

        sublist = os.listdir(map_prefix_path)
        num_sub = len(sublist)
        for j in range(num_sub):
            map_name = os.path.join(map_prefix_path, sublist[j])

            # Read distance map
            if input_format == 'npy':
                disMap1 = np.load(map_name).astype(np.float32)
            elif input_format == 'nii':
                disMap1 = sitk.GetArrayFromImage(sitk.ReadImage(map_name, sitk.sitkFloat32))
            else:
                raise ValueError("input_format must be 'npy' or 'nii'")

            # Convert distance map to binary mask for connected component labeling
            target1 = (disMap1 > distance_threshold).astype(np.float32)

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)

            # Normalize each connected component by its local maximum
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                if localMax > 0:  # avoid division by zero
                    disMap1[local] /= localMax
            print('max', disMap1.max())

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(map_name)
            print(saved_name)
            np.save(saved_name, disMap1)


def map_NormInverseDistanceMap(map_path, numberOfcases, saved_path, distance_threshold=0.0, input_format='npy'):
    """
    Normalize distance map with inverse transform using the same method as seg_NormInverseDistanceMap.
    Normalization:
    - disMap[local] = localMax + 1 - disMap[local] (inverse)
    - disMap[local] /= localMax (normalize)

    Args:
        map_path: path to input distance map files
        saved_path: path to save normalized inverse distance maps
        distance_threshold: threshold to convert distance map to binary mask for labeling
        input_format: 'npy' or 'nii' - format of input distance map files
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)
    s = generate_binary_structure(3, 3)

    for i in range(numberOfcases + 1):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        map_prefix_path = os.path.join(map_path, prefix)
        if not os.path.isdir(map_prefix_path):
            continue

        sublist = os.listdir(map_prefix_path)
        num_sub = len(sublist)

        for j in range(num_sub):
            map_name = os.path.join(map_prefix_path, sublist[j])
            print('Processing:', map_name)

            # Read distance map
            if input_format == 'npy':
                disMap1 = np.load(map_name).astype(np.float32)
            elif input_format == 'nii':
                disMap1 = sitk.GetArrayFromImage(sitk.ReadImage(map_name, sitk.sitkFloat32))
            else:
                raise ValueError("input_format must be 'npy' or 'nii'")
            
            #invert the distance map values
            disMap1 = -disMap1
            # Set negative values to zero
            disMap1[disMap1 < 0] = 0
            

            # Convert distance map to binary mask for connected component labeling
            target1 = (disMap1 > distance_threshold).astype(np.float32)

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)

            # Apply inverse normalization for each connected component
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                print('label id=', id)
                print('localMax=', localMax)
                if localMax > 0:  # avoid division by zero
                    disMap1[local] = localMax + 1 - disMap1[local]  # inverse
                    disMap1[local] /= localMax  # normalize
            print('max', disMap1.max())

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(map_name)
            print(saved_name)
            np.save(saved_name, disMap1)


def map_InverseDistanceMap(map_path, numberOfcases, saved_path, distance_threshold=0.0, input_format='npy'):
    """
    Apply inverse transform to distance map using the same method as seg_InverseDistanceMap.
    Inverse: disMap[local] = localMax + 1 - disMap[local]

    Args:
        map_path: path to input distance map files
        saved_path: path to save inverse distance maps
        distance_threshold: threshold to convert distance map to binary mask for labeling
        input_format: 'npy' or 'nii' - format of input distance map files
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)
    s = generate_binary_structure(3, 3)

    for i in range(numberOfcases):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        map_prefix_path = os.path.join(map_path, prefix)
        if not os.path.isdir(map_prefix_path):
            continue

        sublist = os.listdir(map_prefix_path)
        num_sub = len(sublist)
        for j in range(num_sub):
            map_name = os.path.join(map_prefix_path, sublist[j])

            # Read distance map
            if input_format == 'npy':
                disMap1 = np.load(map_name).astype(np.float32)
            elif input_format == 'nii':
                disMap1 = sitk.GetArrayFromImage(sitk.ReadImage(map_name, sitk.sitkFloat32))
            else:
                raise ValueError("input_format must be 'npy' or 'nii'")

            # Convert distance map to binary mask for connected component labeling
            target1 = (disMap1 > distance_threshold).astype(np.float32)

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)

            # Apply inverse for each connected component
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                disMap1[local] = localMax + 1 - disMap1[local]  # inverse
            print('max', disMap1.max())

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(map_name)
            print(saved_name)
            np.save(saved_name, disMap1)


def map_SignNormDistanceMap(map_path, numberOfcases, saved_path, distance_threshold=0.0, input_format='npy'):
    """
    Create signed normalized distance map using the same method as seg_SignNormDistanceMap.
    Uses foreground distance map (normalized) minus background distance map (normalized).

    Args:
        map_path: path to input distance map files (foreground only)
        saved_path: path to save signed normalized distance maps
        distance_threshold: threshold to convert distance map to binary mask
        input_format: 'npy' or 'nii' - format of input distance map files
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)
    s = generate_binary_structure(3, 3)

    from scipy.ndimage import distance_transform_edt

    for i in range(numberOfcases):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        map_prefix_path = os.path.join(map_path, prefix)
        if not os.path.isdir(map_prefix_path):
            continue

        sublist = os.listdir(map_prefix_path)
        num_sub = len(sublist)
        for j in range(num_sub):
            map_name = os.path.join(map_prefix_path, sublist[j])

            # Read distance map (foreground)
            if input_format == 'npy':
                disMap1 = np.load(map_name).astype(np.float32)
            elif input_format == 'nii':
                disMap1 = sitk.GetArrayFromImage(sitk.ReadImage(map_name, sitk.sitkFloat32))
            else:
                raise ValueError("input_format must be 'npy' or 'nii'")

            # Convert distance map to binary mask
            target1 = (disMap1 > distance_threshold).astype(np.float32)

            # Compute background distance map
            disMap0 = distance_transform_edt(np.logical_not(target1)).astype(np.float32)

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)

            # Normalize foreground distance map
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                if localMax > 0:
                    disMap1[local] /= localMax
            print('max', disMap1.max())

            # Normalize background distance map
            localMax0 = disMap0.max()
            local0 = np.where(label_lesion == 0)
            localMax00 = disMap0[local0].max()
            if localMax0 != localMax00 and disMap0[local0].sum() != disMap0.sum():
                print('Warning: localMax0 != localMax00')
            if localMax0 > 0:
                disMap0[local0] /= localMax0

            # Create signed distance map
            disMap = disMap1 - disMap0

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(map_name)
            print(saved_name)
            np.save(saved_name, disMap)


def map_SignNormInverseDistanceMap(map_path, numberOfcases, saved_path, distance_threshold=0.0, input_format='npy'):
    """
    Create signed normalized inverse distance map using the same method as seg_SignNormInverseDistanceMap.

    Args:
        map_path: path to input distance map files (foreground only)
        saved_path: path to save signed normalized inverse distance maps
        distance_threshold: threshold to convert distance map to binary mask
        input_format: 'npy' or 'nii' - format of input distance map files
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)
    s = generate_binary_structure(3, 3)

    from scipy.ndimage import distance_transform_edt

    for i in range(numberOfcases):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        map_prefix_path = os.path.join(map_path, prefix)
        if not os.path.isdir(map_prefix_path):
            continue

        sublist = os.listdir(map_prefix_path)
        num_sub = len(sublist)
        for j in range(num_sub):
            map_name = os.path.join(map_prefix_path, sublist[j])

            # Read distance map (foreground)
            if input_format == 'npy':
                disMap1 = np.load(map_name).astype(np.float32)
            elif input_format == 'nii':
                disMap1 = sitk.GetArrayFromImage(sitk.ReadImage(map_name, sitk.sitkFloat32))
            else:
                raise ValueError("input_format must be 'npy' or 'nii'")

            # Convert distance map to binary mask
            target1 = (disMap1 > distance_threshold).astype(np.float32)

            # Compute background distance map
            disMap0 = distance_transform_edt(np.logical_not(target1)).astype(np.float32)

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)

            # Apply inverse normalization to foreground
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                if localMax > 0:
                    disMap1[local] = localMax + 1 - disMap1[local]  # inverse
                    disMap1[local] /= localMax  # normalize
            print('max', disMap1.max())

            # Normalize background distance map (no inverse for background)
            localMax0 = disMap0.max()
            local0 = np.where(label_lesion == 0)
            localMax00 = disMap0[local0].max()
            if localMax0 != localMax00:
                print('Warning: localMax0 != localMax00')
            if localMax0 > 0:
                disMap0[local0] /= localMax0
            print('max', disMap0.max())

            # Create signed distance map
            disMap = disMap1 - disMap0

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(map_name)
            print(saved_name)
            np.save(saved_name, disMap)


def check_normalization(original_map_path, normalized_map_path, check_path, num_cases=5):
    """
    Check normalization results by visualizing original and normalized distance maps.

    Args:
        original_map_path: path to original distance map files
        normalized_map_path: path to normalized distance map files
        check_path: path to save visualization images
        num_cases: number of cases to check
    """
    # Clear saved dir
    if os.path.exists(check_path) is True:
        shutil.rmtree(check_path)
    os.makedirs(check_path)

    for i in range(num_cases):
        prefix = 'segmentation-' + str(i)
        print(prefix)

        orig_prefix_path = os.path.join(original_map_path, prefix)
        norm_prefix_path = os.path.join(normalized_map_path, prefix)

        if not os.path.isdir(orig_prefix_path) or not os.path.isdir(norm_prefix_path):
            continue

        sublist = os.listdir(orig_prefix_path)
        num_sub = len(sublist)

        for j in range(min(num_sub, 3)):  # check first 3 sub-images
            orig_image = sitk.ReadImage(os.path.join(orig_prefix_path, sublist[j]), sitk.sitkFloat32)
            orig_map = sitk.GetArrayFromImage(orig_image)
            norm_map = np.load(os.path.join(norm_prefix_path, sublist[j].replace('nii', 'npy')), allow_pickle=True)

            new_path = os.path.join(check_path, prefix)
            if not os.path.exists(new_path):
                os.makedirs(new_path)

            z = np.any(orig_map > 0, axis=(1, 2))
            if z.any():
                start_slice, end_slice = np.where(z)[0][[0, -1]]
                mid_slice = (start_slice + end_slice) // 2

                plt.figure(figsize=(12, 4))
                plt.subplot(131)
                plt.imshow(orig_map[mid_slice])
                plt.axis('off')
                plt.title('Original Map')
                plt.colorbar()

                plt.subplot(132)
                plt.imshow(norm_map[mid_slice])
                plt.axis('off')
                plt.title('Normalized Map')
                plt.colorbar()

                plt.subplot(133)
                plt.imshow(norm_map[mid_slice] - orig_map[mid_slice])
                plt.axis('off')
                plt.title('Difference')
                plt.colorbar()

                plt.tight_layout()
                plt.savefig(os.path.join(new_path, sublist[j][:-4] + '.png'))
                plt.close()


if __name__ == '__main__':
    start_time = time.time()
    logfile = './printLog_normalize'
    if os.path.isfile(logfile):
        os.remove(logfile)
    sys.stdout = Logger(logfile)  # see utils.py

    ##########hyperparameters##########
    # Adjust these paths to your actual data directories
    map_path = "/home/lifengliu/deepDMData/Preprocessed_DistanceMap_S5/map"  # Input distance map path
    distance_threshold = 0.0  # Threshold for converting distance map to binary mask
    input_format = 'nii'  # 'npy' or 'nii' - format of input distance map files

    # Output paths for different normalization methods
    norm_inverse_map_path = "/home/lifengliu/deepDMData/Preprocessed_DistanceMap_S5/NormInverseMap-Fixed/"
    ##########end hyperparameters#######

    print('=' * 80)
    print('Normalize Distance Map Script')
    print('=' * 80)
    print('Input distance map path:', map_path)
    print('Distance threshold:', distance_threshold)
    print('Input format:', input_format)
    print('Output path (Norm Inverse):', norm_inverse_map_path)
    print('=' * 80)
    print()

    print('####Processing: Normalize inverse distance map')
    print('This will process all cases in the input directory')
    print('Normalization method: disMap[local] = (localMax + 1 - disMap[local]) / localMax')
    print()

    check_normalization(map_path, norm_inverse_map_path, check_path="/home/lifengliu/deepDMData/NormalizationCheck/", num_cases=5);
    
    exit()

    map_NormInverseDistanceMap(map_path, 92, norm_inverse_map_path, distance_threshold, input_format=input_format)

    print()
    print('=' * 80)
    print('Processing completed!')
    print('Time {:.3f} min'.format((time.time() - start_time) / 60))
    print(time.strftime('%Y/%m/%d-%H:%M:%S', time.localtime()))
    print('=' * 80)

    # Optional: Uncomment below to run other normalization methods
    #
    # print('\n####Example 1: Normalize distance map (standard normalization)')
    # normalized_map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/NormDistanceMap/"
    # map_NormDistanceMap(map_path, normalized_map_path, distance_threshold, input_format='npy')
    #
    # print('\n####Example 3: Inverse distance map (no normalization)')
    # inverse_map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/InverseDistanceMap/"
    # map_InverseDistanceMap(map_path, inverse_map_path, distance_threshold, input_format='npy')
    #
    # print('\n####Example 4: Signed normalized distance map')
    # sign_norm_map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/SignNormDistanceMap/"
    # map_SignNormDistanceMap(map_path, sign_norm_map_path, distance_threshold, input_format='npy')
    #
    # print('\n####Example 5: Signed normalized inverse distance map')
    # sign_norm_inverse_map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/SignNormInverseDistanceMap/"
    # map_SignNormInverseDistanceMap(map_path, sign_norm_inverse_map_path, distance_threshold, input_format='npy')
    #
    # print('\n####Example 6: Check normalization results')
    # check_path = "/data/lihuiyu/LiTS/Valid_results/NormalizationCheck/"
    # check_normalization(map_path, normalized_map_path, check_path, num_cases=5)
