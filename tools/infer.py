# encoding:utf-8
import argparse
import json
import os
import re
import time

import cv2
import mmcv
import numpy as np
import skimage
import torch
from matplotlib import pyplot as plt
from mmcv import Config, DictAction
from mmcv.runner import load_checkpoint
from pathlib import Path
import PIL

from mmdet.apis.test import score_filter
from mmdet.datasets.pipelines import to_tensor
from mmdet.models import build_detector, DualRecon
from mmdet.utils import build_dp
from tools.to_3d import save_3dbuilding
from tools.py3dtilers.GeojsonTiler.GeojsonTiler import GeojsonTiler




def merge_filenames(file1, file2):
    # 去除文件后缀
    name1 = Path(file1).stem
    name2 = Path(file2).stem

    # 使用正则表达式匹配坐标部分（L开头或包含方括号）
    def split_name(name):
        match = re.search(r'(L\d+.*|\[.*\])', name)
        if match:
            coord_part = match.group()
            prefix = name[:match.start()].rstrip('_')
            return prefix, coord_part
        return name, ''

    # 分割前缀和坐标部分
    prefix1, coord1 = split_name(name1)
    prefix2, coord2 = split_name(name2)

    # 提取来源标识（前缀最后一个下划线后的部分）
    source1 = prefix1.split('_')[-1]
    source2 = prefix2.split('_')[-1]

    # 合并基础名称（去除来源后的前缀）
    base1 = '_'.join(prefix1.split('_')[:-1])
    base2 = '_'.join(prefix2.split('_')[:-1])

    # 确保基础名称相同
    assert base1 == base2, f"基础名称不一致: {base1} vs {base2}"
    assert coord1 == coord2, f"坐标部分不一致: {coord1} vs {coord2}"

    # 构建新文件名
    merged_source = f"{source1}vs{source2}"
    return f"{base1}_{merged_source}_{coord1}"

def parse_args():
    parser = argparse.ArgumentParser(
        description='MMDet test (and eval) a model')
    parser.add_argument('checkpoint', help='checkpoint file')
    parser.add_argument('--model-config', default='configs/_base_/models/dualrecon_r50.py')
    parser.add_argument('--data-config',default='configs/_base_/datasets/building_dual.py')
    parser.add_argument('--out')
    parser.add_argument('--images-view-1',nargs='+',type=str,default=['examples/beijing_t1_L81_00831_784271[1024, 0].png','examples/shanghai_arg__L18_107176_219464__0_1024.png'])
    parser.add_argument('--images-view-2',nargs='+',type=str,default=['examples/beijing_t2_L81_00831_784271[1024, 0].png','examples/shanghai_google__L18_107176_219464__0_1024.png'])
    parser.add_argument('--color-type',default='rgb',choices=['rgb','bgr'])
    parser.add_argument('--show', action='store_true', help='show results')
    parser.add_argument('--uses_img2_texture', action='store_true', help='use img1 texture')
    parser.add_argument(
        '--score-thr',
        type=float,
        default=0.5,
        help='score threshold (default: 0.5)')
    parser.add_argument(
        '--gpu-ids',
        type=int,
        default=[0],
        nargs='+',
        help='ids of gpus to use ')
    args = parser.parse_args()
    return args

def main():
    args = parse_args()
    assert len(args.images_view_1) == len(args.images_view_2) and len(args.images_view_1) > 0,\
        "View 1 and View 2 must have the same number of images"
    show_gt=False

    model_cfg = Config.fromfile(args.model_config)
    data_cfg = Config.fromfile(args.data_config)
    # set cudnn_benchmark
    if model_cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True
    model_cfg.model.pretrained = None
    if model_cfg.model.get('neck'):
        if model_cfg.model.neck.get('rfp_backbone'):
            if model_cfg.model.neck.rfp_backbone.get('pretrained'):
                model_cfg.model.neck.rfp_backbone.pretrained = None

    if args.gpu_ids is not None:
        model_cfg.gpu_ids = args.gpu_ids
    else:
        model_cfg.gpu_ids = [0]
    torch.cuda.set_device(model_cfg.gpu_ids[0])

    map_scale = 0.59  # meter per pixel
    # build the model and load checkpoint
    model = build_detector(model_cfg.model, train_cfg=None, test_cfg=model_cfg.test_cfg)
    model = build_dp(model,device_ids=args.gpu_ids)
    model.eval()
    load_checkpoint(model, args.checkpoint, map_location='cpu')

    if args.out is None:
        args.out=r'.\work_dir\3d_output'
    img1_paths = []
    img2_paths = []
    pitch_ratios = []
    geojson_out_dirs = []
    tile_out_dirs = []

    with open(data_cfg.test_ann_file) as f:
        anno = json.load(f)
    for img1,img2 in zip(args.images_view_1,args.images_view_2):
        img1_paths.append(img1)
        img2_paths.append(img2)
        for img_anno in anno['images']:
            if img_anno['file1_name'] == img1 and img_anno['file2_name'] == img2:
                if img_anno.get('pitch_ratio'):
                    pitch_ratios.append(img_anno['pitch_ratio'])
                else:
                    pitch_ratios.append(6.5)
                break
        geojson_out_dirs.append(os.path.join(args.out, 'geojson', merge_filenames(img1,img2)))
        tile_out_dirs.append(os.path.join(args.out,'3dtiles', merge_filenames(img1,img2)))
    times=[]
    for img1_path,img2_path, pitch_ratio,geojson_out_dir,tile_out_dir in zip(img1_paths,img2_paths,pitch_ratios,geojson_out_dirs,tile_out_dirs):
        time0=time.time()
        img1=np.array(PIL.Image.open(img1_path))
        img2=np.array(PIL.Image.open(img2_path))

        img1_bgr = img1[:, :, ::-1]
        img2_bgr = img2[:, :, ::-1]
        if args.color_type=='bgr':
            img1_tensor=mmcv.imnormalize(img1_bgr, np.array(data_cfg.img_norm_cfg['mean']), np.array(data_cfg.img_norm_cfg['std']),
                                        np.array(data_cfg.img_norm_cfg['to_rgb']))
            img2_tensor=mmcv.imnormalize(img2_bgr, np.array(data_cfg.img_norm_cfg['mean']), np.array(data_cfg.img_norm_cfg['std']),
                                        np.array(data_cfg.img_norm_cfg['to_rgb']))
        else:
            img1_tensor = mmcv.imnormalize(img1, np.array(data_cfg.img_norm_cfg['mean']),
                                          np.array(data_cfg.img_norm_cfg['std']),
                                          np.array(data_cfg.img_norm_cfg['to_rgb']))
            img2_tensor = mmcv.imnormalize(img2, np.array(data_cfg.img_norm_cfg['mean']),
                                          np.array(data_cfg.img_norm_cfg['std']),
                                          np.array(data_cfg.img_norm_cfg['to_rgb']))
        img1_tensor=to_tensor(img1_tensor.transpose(2, 0, 1))
        img2_tensor=to_tensor(img2_tensor.transpose(2, 0, 1))

        img_metas = [[data_cfg.meta_template]]
        img_metas[0][0]['pitch_ratio'] = pitch_ratio
        score_thr=0.5


        with torch.no_grad():
            # result = _align_result(model(return_loss=False, rescale=True, **data))
            result = model(return_loss=False, rescale=True, img1=[img1_tensor[None,:]], img2=[img2_tensor[None,:]],img_metas=img_metas)
        if isinstance(result, tuple):

            result = [result]
        result = score_filter(result, score_thr)

        print("model infer time:", time.time() - time0)


        if args.show:
            DualRecon.show_result(None, img1_bgr, img2_bgr, result[0],
                             show=True,score_thr=0.5)

        os.makedirs(geojson_out_dir, exist_ok=True)
        if args.uses_img2_texture:
            roof_masks = result[0][2][0]
            offsets = result[0][4][0]
        else:
            roof_masks=result[0][1][0]
            offsets=result[0][3][0]

        polygon_roof = []
        for roof in roof_masks:
            # 提取轮廓
            contours = skimage.measure.find_contours(roof, 0.5)
            if contours:
                simplified_contours = []
                for contour in contours:
                    # 将轮廓转换为cv2可接受的格式
                    contour_cv = contour.astype(np.float32)
                    # 使用cv2.approxPolyDP简化多边形
                    # 0.02 * cv2.arcLength(contour_cv, True) 表示近似精度，这里设置为轮廓周长的2%
                    epsilon = 0.005 * cv2.arcLength(contour_cv, True)
                    simplified = cv2.approxPolyDP(contour_cv, epsilon, True)
                    simplified_contours.append(simplified.reshape(-1, 2))
                polygon_roof.append(simplified_contours)
            else:
                polygon_roof.append([])


            building_dicts=[{'roof_mask':ply[0][:,::-1],'offset':off} for ply,off in zip(polygon_roof,offsets) if len(ply)>0]
        height_scale = 1 / (pitch_ratio * map_scale)
        if args.uses_img2_texture:
            save_3dbuilding(img=img2, building_dicts=building_dicts,
                            outdir=geojson_out_dir, height_scale=height_scale)
        else:
            save_3dbuilding(img=img1, building_dicts=building_dicts,
                            outdir=geojson_out_dir,height_scale=height_scale)

        os.makedirs(tile_out_dir, exist_ok=True)
        geojson_tiler = GeojsonTiler()
        geojson_tiler.parse_command_line(
            path=[geojson_out_dir+'\\buildings.geojson',
                 geojson_out_dir+'\\base_map.geojson'],
            out_dir=tile_out_dir)
        properties = ['height', 'height',
                      'width', 'LARGEUR',
                      'prec', 'PREC_ALTI',
                      'z', 'NONE']
        tileset = geojson_tiler.from_geojson_directory(properties)
        if tileset is not None:
            print("Writing tileset in",tile_out_dir)
            tileset.write_as_json(tile_out_dir)
        times.append(time.time()-time0)
    print(times)
    print(np.mean(times))

if __name__ == '__main__':
    main()
