dataset_type = "BuildingDual"
data_root = "path_to_data"
img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type="Load2ViewImageFromFile"),
    dict(
        type="Load2ViewAnnotations",
        with_bbox=True,
        with_roof_mask=True,
        with_offset=True,
        with_height=True,
    ),
    dict(type="Resize", img_scale=(1024, 1024), keep_ratio=True),
    dict(type="RandomFlip", flip_ratio=0.5, direction=["horizontal", "vertical"]),
    dict(type="Normalize", **img_norm_cfg),
    dict(type="Pad", size_divisor=32),
    dict(type="DualViewFormatBundle"),
    dict(
        type="Collect",
        keys=["img1","img2", "gt_bboxes", "gt_labels", "gt_roof1_masks","gt_roof2_masks", "gt_offsets1","gt_offsets2", "gt_para_offsets"],
        meta_keys=(
            "filename1",
            "filename2",
            "ori_filename1",
            "ori_filename2",
            "ori_shape",
            "img_shape",
            "pad_shape",
            "scale_factor",
            "flip",
            "flip_direction",
            "img_norm_cfg",
        )
    ),
]

test_pipeline = [
    dict(type="Load2ViewImageFromFile"),
    dict(
        type="MultiScaleFlipAug",
        img_scale=(1024, 1024),
        flip=False,
        transforms=[
            dict(type="Resize", keep_ratio=True),
            dict(type="RandomFlip", flip_ratio=0.5),
            dict(type="Normalize", **img_norm_cfg),
            dict(type="Pad", size_divisor=32),
            dict(type="ImageToTensor", keys=["img1","img2"]),
            dict(type="Collect", keys=["img1","img2"],meta_keys=(
            "filename1",
            "filename2",
            "ori_filename1",
            "ori_filename2",
            "ori_shape",
            "img_shape",
            "pad_shape",
            "scale_factor",
            "flip",
            "flip_direction",
            "img_norm_cfg",
            )),
        ],
    ),
]

train_ann_file = data_root + r"/train_annotations.json"
img_prefix = data_root + r'/train/images'
test_ann_file= data_root+r'/test_annotations.json'
test_img_prefix= data_root+r'/test/images'

data = dict(
    samples_per_gpu=1,
    workers_per_gpu=0,
    train=dict(
        type=dataset_type,
        ann_file=train_ann_file,
        img_prefix=img_prefix,
        mask_type="roof",
        pipeline=train_pipeline,
    ),
    val=dict(
        type=dataset_type,
        ann_file=test_ann_file,
        img_prefix=test_img_prefix,
        bbox_type="building",
        gt_footprint_csv_file="",
        pipeline=test_pipeline,
    ),
    test=dict(
        type=dataset_type,
        ann_file=test_ann_file,
        img_prefix=test_img_prefix,
        bbox_type="building",
        gt_footprint_csv_file="",
        pipeline=test_pipeline,
    ),
)
evaluation = dict(interval=1, metric=["bbox", "segm"])

import numpy as np
meta_template={ 'filename1': 'path_to_filename1.png',
                          'filename2': 'path_to_filename2.png',
                          'flip': False, 'flip_direction': None,
                          'img_norm_cfg': {'mean': [123.675, 116.28, 103.53], 'std': [58.395, 57.12, 57.375],
                                           'to_rgb': True}, 'img_shape': (1024, 1024, 3),
                          'ori_filename1': 'filename1.png',
                          'ori_filename2': 'filename2.png',
                          'ori_shape': (1024, 1024, 3), 'pad_shape': (1024, 1024, 3), 'scale_factor': np.array([1.,1.,1.,1.],dtype=np.float32),
                          }