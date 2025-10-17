# Copyright (c) OpenMMLab. All rights reserved.
# encoding:utf-8
import csv
import os
import os.path as osp
import pickle
import shutil
import tempfile
import time
import numpy as np

import mmcv
import torch
import torch.distributed as dist
from mmcv.image import tensor2imgs
from mmcv.runner import get_dist_info

from mmdet.core import encode_mask_results
from mmdet.models import DualRecon
from mmdet.models.utils import offset_roof_to_footprint


def single_gpu_test(model, data_loader, show=False, out_dir=None, show_score_thr=0.3,show_interval=100,ep=None,single_view_baseline=False):
    model.eval()
    results = []
    dataset = data_loader.dataset
    PALETTE = getattr(dataset, "PALETTE", None)
    prog_bar = mmcv.ProgressBar(len(dataset))
    batch_size=1

    for i, data in enumerate(data_loader):
        # 与eval1by1一样：保证输出的result是 [bbox,roof1,roof2,offset1,offset2,para_offset,footprint]
        with torch.no_grad():
            # result = _align_result(model(return_loss=False, rescale=True, **data))
            result = model(return_loss=False, rescale=True, **data)
        batch_size = len(result[0])
        if isinstance(result, tuple):
            result = [result]
        result = score_filter(result, show_score_thr)

        out_img_names = []
        img_metas = data["img_metas"][0].data[0]
        for img_meta in img_metas:
            img1_name, img2_name = img_meta['ori_filename1'], img_meta['ori_filename2']
            vs_info = img1_name.split('_')[1] + 'vs' + img2_name.split('_')[1]
            out_img_name = img1_name.split('_')[0] + '_' + vs_info + \
                           img1_name[img1_name.find('_', img1_name.find('_') + 1):]
            if ep is not None:
                out_img_name=out_img_name.split('.')[0]+'_ep%d.png'%ep
            out_img_names.append(out_img_name)
        if (show or out_dir) and i%show_interval==0:
            img1s_tensor, img2s_tensor = [data["img1"][0], data["img2"][0]]
            # for vis_result, img_tensor in zip(vis_results, [data["img1"].data[0], data["img2"].data[0]]):
            img1s = tensor2imgs(img1s_tensor, **img_metas[0]["img_norm_cfg"])
            img2s = tensor2imgs(img2s_tensor, **img_metas[0]["img_norm_cfg"])
            assert len(img1s) == len(img2s) == len(img_metas)

            for i, (img1, img2, img_meta) in enumerate(zip(img1s, img2s, img_metas)):
                h, w, _ = img_meta["img_shape"]
                img1_show = img1[:h, :w, :]
                img2_show = img2[:h, :w, :]

                ori_h, ori_w = img_meta["ori_shape"][:-1]
                img1_show = mmcv.imresize(img1_show, (ori_w, ori_h))
                img2_show = mmcv.imresize(img2_show, (ori_w, ori_h))

                if out_dir:
                    out_file = osp.join(out_dir, out_img_names[i])
                else:
                    out_file = None
                DualRecon.show_result(None,
                    img1_show,
                    img2_show,
                    result[i],
                    bbox_color=PALETTE,
                    text_color=PALETTE,
                    # mask_color=PALETTE,
                    show=show,
                    out_file=out_file,
                    score_thr=show_score_thr,
                )
        results.append(_align_result_2v(result[0]))
        for _ in range(batch_size):
            prog_bar.update()
    return results


def score_filter(result,score_thre):
    """

    Args:
        result: list[n_img] of tulpe[4] of
            list[1] of bbox_array[n_obj,5]
            list[1] of keypoint_array[n_obj,7,3] or offset array[n_obj,2]
            list[1] of roof_mask_list[n_obj] of rle_dict/array[512,512]
            list[1] of footprint_mask_list[n_obj] of rle_dict/array[512,512]
        score_thre: float

    Returns:
        filtered_result:tuple(3):与模型的single_test一致的形式：
                    (bbox(list[1] of array[n,5],
                    offset(list[1] of array(n,2),
                    roof(list[1] of ist[n_obj] of array[w,h])
                    footprint(list[1] of list[n_obj] of array[w,h])
    """
    filtered_results=[]
    for single_img_res in result:
        flag=single_img_res[0][0][:,-1]>score_thre
        filtered_result=[]
        filtered_result.append([single_img_res[0][0][flag]]) # filtered_bbox
        for i,result_comp in enumerate(single_img_res[1:]):
            if isinstance(result_comp[0], np.ndarray):
                filtered_result.append([result_comp[0][flag]])
            elif isinstance(result_comp[0],list):
                filtered_result.append([[mask for i,mask in enumerate(result_comp[0]) if flag[i]]])
            else:
                filtered_result.append([None])
        filtered_results.append(tuple(filtered_result))
    return filtered_results

def _apply_offset(mask, offset):
    """应用offset到roof mask生成footprint mask"""
    # 将offset转换为整型像素值
    dx, dy = map(int, offset)

    # 创建新矩阵存放平移后的mask
    shifted_mask = np.zeros_like(mask)
    h, w = mask.shape

    # 计算平移后的坐标范围
    x_start = max(0, dx)
    x_end = min(w, w + dx)
    y_start = max(0, dy)
    y_end = min(h, h + dy)

    # 计算原图对应区域
    src_x_start = max(0, -dx)
    src_x_end = w - max(0, dx)
    src_y_start = max(0, -dy)
    src_y_end = h - max(0, dy)

    # 执行平移
    shifted_mask[y_start:y_end, x_start:x_end] = mask[src_y_start:src_y_end, src_x_start:src_x_end]
    return shifted_mask


def _align_result(result):
    """
        array masks-> rle encoding
        Args:
            result (tuple 3):
                bbox list[1] of array[n_obj,5]
                mask list[1] of list[1] of list[n_obj] of array[1024,1024]
                offset tuple[2] of array[n_obj,2],feat_vis or list[1] of array[n_obj,2]
                mask list[1] of list[1] of list[n_obj] of array[1024,1024]
        Returns:
            list[1] of tuple[4]:
                bbox
                encoded_roof_mask:list[1] of list[n_obj] of rle_dict[2]
                offset
                encoded_footprint_mask:list[1] of list[n_obj] of rle_dict[2]
        """
    (
        bbox_results,
        mask_results,
        offset_results,
        footprint_mask_results,
    ) = result

    encoded_mask_results = (
        [encode_mask_results(mask_result) for mask_result in mask_results]
        if mask_results[0] is not None
        else None
    )
    encoded_footprint_mask_results = (
        [
            encode_mask_results(footprint_mask_result)
            for footprint_mask_result in footprint_mask_results
        ]
        if len(footprint_mask_results)>0
        else footprint_mask_results
    )

    result=[(bbox_results,encoded_mask_results[0],offset_results,encoded_footprint_mask_results[0])]

    return result


def _align_result_2v(result):
    """

    Args:
        result: list[6+] of
            merged_bboxes_out: list[b] of array[n,5]
            roof1_masks_out: list[b] of list[n_obj] of array[w,h]
            roof2_masks_out: list[b] of list[n_obj] of array[w,h]
            offset1s_out:list[1] of offset1_array[n_obj=2000,2]
            offset2s_out:list[1] of offset1_array[n_obj=2000,2]
            para_offset:list[1] of offset1_array[n_obj=2000,2] or None
            footprint_masks_out: list[b]  of list[n_obj] of array[w,h]
            ...

    Returns:
        object: 其他不变，所有的mask改为list[1] of list[1] of list[n_obj] of rle_dict{size,count,}
    """
    (
        bbox_results,
        mask1_results,
        mask2_results,
        offset1_results,
        offset2_results,
        para_offset,
        footprint_masks,
    ) = result[:7]
    encoded_mask1_results = (
        encode_mask_results(mask1_results)
        if mask1_results[0] is not None
        else None
    )
    encoded_mask2_results = (
        encode_mask_results(mask2_results)
        if mask2_results[0] is not None
        else None
    )
    if footprint_masks[0] is not None:
        if footprint_masks[0][0].dtype==np.float32:
            footprint_masks=np.array(footprint_masks)>0
        footprint_masks_results=encode_mask_results(footprint_masks)
    else:
        footprint_masks_results=None

    result=(bbox_results,
            encoded_mask1_results,
            encoded_mask2_results,
            offset1_results,
            offset2_results,
            para_offset,
            footprint_masks_results,)
    return result

def multi_gpu_test(model, data_loader, tmpdir=None, gpu_collect=False):
    """Test model with multiple gpus.

    This method tests model with multiple gpus and collects the results
    under two different modes: gpu and cpu modes. By setting 'gpu_collect=True'
    it encodes results to gpu tensors and use gpu communication for results
    collection. On cpu mode it saves the results on different gpus to 'tmpdir'
    and collects them by the rank 0 worker.

    Args:
        model (nn.Module): Model to be tested.
        data_loader (nn.Dataloader): Pytorch data loader.
        tmpdir (str): Path of directory to save the temporary results from
            different gpus under cpu mode.
        gpu_collect (bool): Option to use either gpu or cpu to collect results.

    Returns:
        list: The prediction results.
    """
    model.eval()
    results = []
    dataset = data_loader.dataset
    rank, world_size = get_dist_info()
    if rank == 0:
        prog_bar = mmcv.ProgressBar(len(dataset))
    time.sleep(2)  # This line can prevent deadlock problem in some cases.

    for i, data in enumerate(data_loader):
        with torch.no_grad():
            result = _align_result(model(return_loss=False, rescale=True, **data))

        results += result

        if rank == 0:
            batch_size = len(result)
            for _ in range(batch_size * world_size):
                prog_bar.update()

    if gpu_collect:
        results = collect_results_gpu(results, len(dataset))
    else:
        results = collect_results_cpu(results, len(dataset), tmpdir)
    return results


def collect_results_cpu(result_part, size, tmpdir=None):
    rank, world_size = get_dist_info()
    # create a tmp dir if it is not specified
    if tmpdir is None:
        MAX_LEN = 512
        # 32 is whitespace
        dir_tensor = torch.full((MAX_LEN,), 32, dtype=torch.uint8, device="cuda")
        if rank == 0:
            mmcv.mkdir_or_exist(".dist_test")
            tmpdir = tempfile.mkdtemp(dir=".dist_test")
            tmpdir = torch.tensor(bytearray(tmpdir.encode()), dtype=torch.uint8, device="cuda")
            dir_tensor[: len(tmpdir)] = tmpdir
        dist.broadcast(dir_tensor, 0)
        tmpdir = dir_tensor.cpu().numpy().tobytes().decode().rstrip()
    else:
        mmcv.mkdir_or_exist(tmpdir)
    # dump the part result to the dir
    mmcv.dump(result_part, osp.join(tmpdir, f"part_{rank}.pkl"))
    dist.barrier()
    # collect all parts
    if rank != 0:
        return None
    else:
        # load results of all parts from tmp dir
        part_list = []
        for i in range(world_size):
            part_file = osp.join(tmpdir, f"part_{i}.pkl")
            part_list.append(mmcv.load(part_file))
        # sort the results
        ordered_results = []
        for res in zip(*part_list):
            ordered_results.extend(list(res))
        # the dataloader may pad some samples
        ordered_results = ordered_results[:size]
        # remove tmp dir
        shutil.rmtree(tmpdir)
        return ordered_results


def collect_results_gpu(result_part, size):
    rank, world_size = get_dist_info()
    # dump result part to tensor with pickle
    part_tensor = torch.tensor(
        bytearray(pickle.dumps(result_part)), dtype=torch.uint8, device="cuda"
    )
    # gather all result part tensor shape
    shape_tensor = torch.tensor(part_tensor.shape, device="cuda")
    shape_list = [shape_tensor.clone() for _ in range(world_size)]
    dist.all_gather(shape_list, shape_tensor)
    # padding result part tensor to max length
    shape_max = torch.tensor(shape_list).max()
    part_send = torch.zeros(shape_max, dtype=torch.uint8, device="cuda")
    part_send[: shape_tensor[0]] = part_tensor
    part_recv_list = [part_tensor.new_zeros(shape_max) for _ in range(world_size)]
    # gather all result part
    dist.all_gather(part_recv_list, part_send)

    if rank == 0:
        part_list = []
        for recv, shape in zip(part_recv_list, shape_list):
            part_list.append(pickle.loads(recv[: shape[0]].cpu().numpy().tobytes()))
        # sort the results
        ordered_results = []
        for res in zip(*part_list):
            ordered_results.extend(list(res))
        # the dataloader may pad some samples
        ordered_results = ordered_results[:size]
        return ordered_results
