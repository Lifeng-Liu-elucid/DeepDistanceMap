import os
import shutil
import time
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from scipy.ndimage.measurements import label
from scipy.ndimage import distance_transform_edt
from scipy.ndimage.morphology import generate_binary_structure
import warnings
warnings.simplefilter("ignore")
from utils import *

def distanceMap_to_binaryMask(map_path, saved_path, threshold=0.0):
    """
    Convert distance map to binary segmentation mask.

    Args:
        map_path: path to distance map files (.npy)
        saved_path: path to save binary masks (.nii)
        threshold: distance map values > threshold will be set as foreground (default: 0.0)
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)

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
            disMap = np.load(map_name)  # load distance map

            # Convert distance map to binary mask
            # Foreground: distance map > threshold
            binary_mask = (disMap > threshold).astype(np.float32)

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('npy', 'nii'))

            # Save as nii file
            # Note: We don't have original spacing/origin/direction info from .npy files
            # Using default spacing (1.0, 1.0, 1.0)
            newImg = sitk.GetImageFromArray(binary_mask)
            newImg.SetSpacing((1.0, 1.0, 1.0))
            sitk.WriteImage(newImg, saved_name)

            print(map_name)
            print(saved_name)


def seg_to_NormDistanceMap(label_id, seg_path, saved_path):
    """
    Generate normalized distance map from segmentation files.
    Uses the same normalization as seg_NormDistanceMap in Preprocess_DistanceMap.py

    Normalization: disMap[local] /= localMax for each connected component

    Args:
        label_id: label value to extract (e.g., 1 for liver, 2 for tumor)
        seg_path: path to segmentation files (.nii)
        saved_path: path to save normalized distance maps (.npy)
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)

    s = generate_binary_structure(3, 3)
    for i in range(131):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        seg_prefix_path = os.path.join(seg_path, prefix)
        if not os.path.isdir(seg_prefix_path):
            continue

        sublist = os.listdir(seg_prefix_path)
        num_sub = len(sublist)
        for j in range(num_sub):
            seg_name = os.path.join(seg_prefix_path, sublist[j])
            seg_array = sitk.GetArrayFromImage(sitk.ReadImage(seg_name, sitk.sitkFloat32))
            target1 = (seg_array >= label_id) * 1.0  # foreground
            disMap1 = distance_transform_edt(target1).astype(np.float32)  # foreground

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                disMap1[local] /= localMax  # normalize by local maximum
            print('max', disMap1.max())

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(seg_name)
            print(saved_name)
            np.save(saved_name, disMap1)


def seg_to_NormInverseDistanceMap(label_id, seg_path, saved_path):
    """
    Generate normalized inverse distance map from segmentation files.
    Uses the same normalization as seg_NormInverseDistanceMap in Preprocess_DistanceMap.py

    Normalization:
    - disMap[local] = localMax + 1 - disMap[local]  (inverse)
    - disMap[local] /= localMax  (normalize)

    Args:
        label_id: label value to extract (e.g., 1 for liver, 2 for tumor)
        seg_path: path to segmentation files (.nii)
        saved_path: path to save normalized inverse distance maps (.npy)
    """
    # Clear saved dir
    if os.path.exists(saved_path) is True:
        shutil.rmtree(saved_path)
    os.makedirs(saved_path)
    s = generate_binary_structure(3, 3)

    for i in range(131):  # 131
        prefix = 'segmentation-' + str(i)
        print(prefix)
        seg_prefix_path = os.path.join(seg_path, prefix)
        if not os.path.isdir(seg_prefix_path):
            continue

        sublist = os.listdir(seg_prefix_path)
        num_sub = len(sublist)
        for j in range(num_sub):
            seg_name = os.path.join(seg_prefix_path, sublist[j])
            seg_array = sitk.GetArrayFromImage(sitk.ReadImage(seg_name, sitk.sitkFloat32))
            target1 = (seg_array == label_id) * 1.0  # foreground
            disMap1 = distance_transform_edt(target1).astype(np.float32)  # foreground

            label_lesion, num_label = label(target1, structure=s, output=np.int16)
            # check if label_id==0 is background or not
            if not target1[label_lesion == 0].all() == 0:
                assert ValueError('label_id==0 is foreground')
            print('num_label=', num_label)
            for id in range(1, num_label + 1, 1):
                local = np.where(label_lesion == id)
                localMax = disMap1[local].max()
                disMap1[local] = localMax + 1 - disMap1[local]  # inverse
                disMap1[local] /= localMax  # normalize
            print('max', disMap1.max())

            new_path = os.path.join(saved_path, prefix)
            if not os.path.exists(new_path):
                os.mkdir(new_path)
            saved_name = os.path.join(new_path, sublist[j].replace('nii', 'npy'))
            print(seg_name)
            print(saved_name)
            np.save(saved_name, disMap1)


def check_conversion(seg_path, map_path, mask_path, check_path, label_id=1):
    """
    Check the conversion results by visualizing segmentation, distance map, and converted mask.

    Args:
        seg_path: path to original segmentation files
        map_path: path to distance map files
        mask_path: path to converted mask files
        check_path: path to save visualization images
        label_id: label value to extract from segmentation
    """
    # Clear saved dir
    if os.path.exists(check_path) is True:
        shutil.rmtree(check_path)
    os.makedirs(check_path)

    for i in range(5):  # check first 5 cases
        prefix = 'segmentation-' + str(i)
        print(prefix)
        seg_prefix_path = os.path.join(seg_path, prefix)
        if not os.path.isdir(seg_prefix_path):
            continue

        sublist = os.listdir(seg_prefix_path)
        num_sub = len(sublist)
        for j in range(min(num_sub, 3)):  # check first 3 sub-images
            seg_array = sitk.GetArrayFromImage(
                sitk.ReadImage(os.path.join(seg_prefix_path, sublist[j]), sitk.sitkFloat32))
            target1 = (seg_array >= label_id) * 1.0

            disMap = np.load(os.path.join(map_path, prefix, sublist[j].replace('nii', 'npy')))

            mask_array = sitk.GetArrayFromImage(
                sitk.ReadImage(os.path.join(mask_path, prefix, sublist[j]), sitk.sitkFloat32))

            new_path = os.path.join(check_path, prefix)
            if not os.path.exists(new_path):
                os.makedirs(new_path)

            z = np.any(disMap, axis=(1, 2))
            if z.any():
                start_slice, end_slice = np.where(z)[0][[0, -1]]
                mid_slice = (start_slice + end_slice) // 2

                plt.figure(figsize=(12, 4))
                plt.subplot(131)
                plt.imshow(target1[mid_slice])
                plt.axis('off')
                plt.title('Original Seg')
                plt.colorbar()

                plt.subplot(132)
                plt.imshow(disMap[mid_slice])
                plt.axis('off')
                plt.title('Distance Map')
                plt.colorbar()

                plt.subplot(133)
                plt.imshow(mask_array[mid_slice])
                plt.axis('off')
                plt.title('Converted Mask')
                plt.colorbar()

                plt.tight_layout()
                plt.savefig(os.path.join(new_path, sublist[j][:-4] + '.png'))
                plt.close()


if __name__ == '__main__':
    start_time = time.time()
    logfile = './printLog_segmask'
    if os.path.isfile(logfile):
        os.remove(logfile)
    sys.stdout = Logger(logfile)  # see utils.py

    # Example usage paths - adjust these to your actual data paths
    seg_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/seg/"
    label_id = 2  # 1 for liver, 2 for tumor

    print('####Example 1: Convert distance map to binary mask')
    map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/NormInverse/"
    mask_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/mask_from_map/"
    # distanceMap_to_binaryMask(map_path, mask_path, threshold=0.0)

    print('\n####Example 2: Generate normalized distance map from segmentation')
    norm_map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/NormDistanceMap_new/"
    # seg_to_NormDistanceMap(label_id, seg_path, norm_map_path)

    print('\n####Example 3: Generate normalized inverse distance map from segmentation')
    norm_inverse_map_path = "/data/lihuiyu/LiTS/Preprocessed_S3_W20040_48/NormInverseDistanceMap_new/"
    # seg_to_NormInverseDistanceMap(label_id, seg_path, norm_inverse_map_path)

    print('\n####Example 4: Check conversion results')
    check_path = "/data/lihuiyu/LiTS/Valid_results/ConversionCheck/"
    # check_conversion(seg_path, map_path, mask_path, check_path, label_id)

    print('\nTime {:.3f} min'.format((time.time() - start_time) / 60))
    print(time.strftime('%Y/%m/%d-%H:%M:%S', time.localtime()))
