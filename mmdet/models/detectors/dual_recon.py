import math
import os

import cv2
import mmcv
import numpy as np
import torch
from mmcv.runner import get_dist_info, auto_fp16
import skimage
import matplotlib.pyplot as plt

from ...core.mask.structures import BitmapMasks
from ..builder import DETECTORS, build_head, build_loss
from ..utils import offset_roof_to_footprint
from .two_stage import TwoStageDetector


@DETECTORS.register_module()
class DualRecon(TwoStageDetector):
    def __init__(
        self,
        backbone,
        rpn_head=None,
        roi_head=None,
        train_cfg=None,
        test_cfg=None,
        neck=None,
        merge_neck=None,
        offset_angle_head=None,
        nadir_angle_head=None,
        loss_offset_angle_consistency=None,
        pretrained=None,
        init_cfg=None,
    ):
        super(DualRecon, self).__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            pretrained=pretrained,
            init_cfg=init_cfg,
        )

        if merge_neck is not None:
            self.merge_neck = build_head(merge_neck)
            self.merge_neck.init_weights()

        if offset_angle_head is not None:
            self.with_offset_angle_head = True
            self.gt_footprint_mask_as_condition = offset_angle_head.pop(
                "gt_footprint_mask_as_condition", False
            )
            self.gt_footprint_mask_repeat_num = offset_angle_head.pop(
                "gt_footprint_mask_repeat_num", 32
            )
            if self.gt_footprint_mask_as_condition:
                offset_angle_head["in_channels"] += self.gt_footprint_mask_repeat_num
            self.offset_angle_head = build_head(offset_angle_head)
            self.offset_angle_head.init_weights()
        else:
            self.with_offset_angle_head = False

        if loss_offset_angle_consistency is not None:
            self.loss_offset_angle_consistency_regular_lambda = loss_offset_angle_consistency.pop(
                "regular_lambda"
            )
            self.loss_offset_angle_consistency = build_loss(loss_offset_angle_consistency)
        else:
            self.loss_offset_angle_consistency_regular_lambda = None
            self.loss_offset_angle_consistency = None

        if nadir_angle_head is not None:
            self.with_nadir_angle_head = True
            self.gt_height_mask_as_condition = nadir_angle_head.pop(
                "gt_height_mask_as_condition", False
            )
            self.gt_height_mask_repeat_num = nadir_angle_head.pop("gt_height_mask_repeat_num", 32)
            if self.gt_height_mask_as_condition:
                nadir_angle_head["in_channels"] += self.gt_height_mask_repeat_num
            self.nadir_angle_head = build_head(nadir_angle_head)
            self.nadir_angle_head.init_weights()
        else:
            self.with_nadir_angle_head = False

        self.anchor_bbox_vis = [[287, 433, 441, 541]]
        self.with_vis_feat = False

        if train_cfg:
            self.pseudo_rpn_bboxes_wh_ratio = train_cfg.pseudo_rpn_bboxes_wh_ratio
            self.offset_scale = train_cfg.offset_scale
            self.resolution = train_cfg.resolution
            self.shrunk_losses = train_cfg.shrunk_losses
            self.shrunk_factor = train_cfg.shrunk_factor
            self.pseudo_rpn_bbox_scale = train_cfg.pseudo_rpn_bbox_scale
            self.use_pred_for_offset_angle_consistency = (
                train_cfg.use_pred_for_offset_angle_consistency
            )
            self.footprint_mask_fro_loss_lambda = train_cfg.footprint_mask_fro_loss_lambda

    @auto_fp16(apply_to=("img1","img2"))
    def forward(self, img1,img2, img_metas, return_loss=True, **kwargs):
        """Calls either :func:`forward_train` or :func:`forward_test` depending
        on whether ``return_loss`` is ``True``.

        Note this setting will change the expected inputs. When
        ``return_loss=True``, img and img_meta are single-nested (i.e. Tensor
        and List[dict]), and when ``resturn_loss=False``, img and img_meta
        should be double nested (i.e.  List[Tensor], List[List[dict]]), with
        the outer list indicating test time augmentations.
        """

        if return_loss:
            return self.forward_train(img1,img2, img_metas, **kwargs)
        else:
            return self.forward_test(img1,img2, img_metas, **kwargs)

    def forward_train(
        self,
        img1,
        img2,
        img_metas,
        gt_bboxes,
        gt_labels,
        gt_bboxes_ignore=None,
        proposals=None,
        gt_offset_angles=None,
        gt_is_semi_supervised_sample=None,
        gt_is_valid_height_sample=None,
        **kwargs,
    ):
        """
        Args:
            img (Tensor): of shape (N, C, H, W) encoding input images.
                Typically these should be mean centered and std scaled.

            img_metas (list[dict]): list of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmdet/datasets/pipelines/formatting.py:Collect`.

            gt_bboxes (list[Tensor]): Ground truth bboxes for each image with
                shape (num_gts, 4) in [tl_x, tl_y, br_x, br_y] format.

            gt_labels (list[Tensor]): class indices corresponding to each box

            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss.

            gt_masks (None | Tensor) : true segmentation masks for each box
                used if the architecture supports a segmentation task.

            proposals : override rpn proposals with custom proposals. Use when
                `with_rpn` is False.

            gt_offsets (None, list[Tensor]): offsets corresponding to each box

            gt_heights (None, list[Tensor]): heights corresponding to each box

            gt_footprint_masks (None, list[Tensor]): footprint mask corresponding to each box

            gt_footprint_bboxes (None, list[Tensor]): footprint bboxes corresponding to each box

            gt_is_semi_supervised_sample(None, int): whether this is a semi-supervised batch


        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        # # vis
        # img_show = img1[0].permute(1, 2, 0).cpu().numpy() / 2 + 0.5
        # results_show = (
        # [gt_bboxes[0].cpu().numpy()], [[gt_roof1_masks[0].masks]], [[gt_roof2_masks[0].masks]], [gt_offsets1[0]],
        # [gt_offsets2[0]], None, None)
        # self.show_result(img_show, results_show,show=True)

        x1 = self.extract_feat(img1)
        x2 = self.extract_feat(img2)

        losses = dict()

        # Judge whether in semi-supervised stage.
        is_semi_supervised_stage = bool(kwargs.pop("is_semi_supervised_stage")[0][0]) if "is_semi_supervised_stage" in kwargs else False

        # Judge whether this batch is a semi-supervised one.
        is_semi_supervised_batch = bool(gt_is_semi_supervised_sample[0][0]) if gt_is_semi_supervised_sample is not None else False

        # Judge whether this batch has valid height annotation.
        is_valid_height_batch = bool(gt_is_valid_height_sample[0][0]) if gt_is_valid_height_sample is not None else True

        # Judge whether the pseudo_gt can be used for BP.
        is_valid_pseudo_gt_for_bp = (
            self.with_offset_angle_head and self.with_nadir_angle_head and is_valid_height_batch
        )

        gt_bboxes_ = gt_bboxes


        merge_x=self.merge_neck(x1,x2)
        # RPN forward and loss.
        if self.with_rpn:
            proposal_cfg = self.train_cfg.get("rpn_proposal", self.test_cfg.rpn)
            rpn_losses, proposal_list = self.rpn_head.forward_train(
                merge_x,
                img_metas,
                gt_bboxes_,
                gt_labels=None,
                gt_bboxes_ignore=gt_bboxes_ignore,
                proposal_cfg=proposal_cfg,
                is_semi_supervised_batch=is_semi_supervised_batch,
                **kwargs,
            )

            # Deal with rpn losses according to config and training samples.
            if is_semi_supervised_batch:
                if is_semi_supervised_stage:
                    # RPN loss should be ignored when training height-invalid batch.
                    if not is_valid_height_batch:
                        rpn_losses["loss_rpn_cls"] = [e * 0.0 for e in rpn_losses["loss_rpn_cls"]]
                        rpn_losses["loss_rpn_bbox"] = [e * 0.0 for e in rpn_losses["loss_rpn_bbox"]]
                    # RPN loss shrinks or not.
                    if "rpn_cls" in self.shrunk_losses:
                        rpn_losses["loss_rpn_cls"] = [
                            e * self.shrunk_factor for e in rpn_losses["loss_rpn_cls"]
                        ]
                    if "rpn_bbox" in self.shrunk_losses:
                        rpn_losses["loss_rpn_bbox"] = [
                            e * self.shrunk_factor for e in rpn_losses["loss_rpn_bbox"]
                        ]
                else:
                    rpn_losses["loss_rpn_cls"] = [e * 0.0 for e in rpn_losses["loss_rpn_cls"]]
                    rpn_losses["loss_rpn_bbox"] = [e * 0.0 for e in rpn_losses["loss_rpn_bbox"]]

            losses.update(rpn_losses)
        else:
            proposal_list = proposals
        # if self.with_offset_angle_head:
        #     if is_semi_supervised_batch:
        #         offset_angles_for_roi = offset_angles_pred
        #     else:
        #         offset_angles_for_roi = gt_offset_angles
        # else:
        #     offset_angles_for_roi = gt_offset_angles
        offset_angles_for_roi = gt_offset_angles

        roi_losses = self.roi_head.forward_train(
            merge_x,
            x1,x2,
            img_metas,
            proposal_list,
            gt_bboxes_,
            gt_labels,
            gt_bboxes_ignore,
            # img=img1
            **kwargs,
        )

        losses.update(roi_losses)

        return losses

    def forward_test(self, img1,img2, img_metas, **kwargs):
        """
        Args:
            imgs (List[Tensor]): the outer list indicates test-time
                augmentations and inner Tensor should have a shape NxCxHxW,
                which contains all images in the batch.
            img_metas (List[List[dict]]): the outer list indicates test-time
                augs (multiscale, flip, etc.) and the inner list indicates
                images in a batch.
        """
        for var, name in [(img1, "imgs"), (img_metas, "img_metas")]:
            if not isinstance(var, list):
                raise TypeError(f"{name} must be a list, but got {type(var)}")

        num_augs = len(img1)
        if num_augs != len(img_metas):
            raise ValueError(
                f"num of augmentations ({len(img1)}) " f"!= num of image meta ({len(img_metas)})"
            )

        # NOTE the batched image size information may be useful, e.g.
        # in DETR, this is needed for the construction of masks, which is
        # then used for the transformer_head.
        for img, img_meta in zip(img1, img_metas):
            batch_size = len(img_meta)
            for img_id in range(batch_size):
                img_meta[img_id]["batch_input_shape"] = tuple(img.size()[-2:])

        if num_augs == 1:
            # proposals (List[List[Tensor]]): the outer list indicates
            # test-time augs (multiscale, flip, etc.) and the inner list
            # indicates images in a batch.
            # The Tensor should have a shape Px4, where P is the number of
            # proposals.
            if "proposals" in kwargs:
                kwargs["proposals"] = kwargs["proposals"][0]
            return self.simple_test(img1[0],img2[0], img_metas[0], **kwargs)
        else:
            assert img1[0].size(0) == 1, (
                "aug test does not support " "inference with batch size " f"{img1[0].size(0)}"
            )
            # TODO: support test augmentation for predefined proposals
            assert "proposals" not in kwargs
            return self.aug_test(img1[0],img2[0], img_metas, **kwargs)


    def simple_test(self, img1,img2,img_metas, proposals=None, rescale=False):
        """Test without augmentation.

        Args:
            img1:
            img2:
            img_metas:
            proposals:
            rescale:
        return:
            list[7] of
                bbox_list list[b] of array[n_obj=2000,5]
                roof1_mask list[b] of list[n_obj] ofarray[w,h]
                roof2_mask ...
                offset1_tuple[2] of
                    offset1_array[n_obj=2000,2]
                    vis_feat[8000,2]
                offset2_tuple ...
                offset_angle [None]
                nadir_angle [None]
        """

        assert self.with_bbox, "Bbox head must be implemented."
        x1 = self.extract_feat(img1)
        x2 = self.extract_feat(img2)
        merge_x = self.merge_neck(x1, x2)
        if proposals is None:
            proposal_list = self.rpn_head.simple_test_rpn(merge_x, img_metas)
        else:
            proposal_list = proposals
        offset_angle = (
            self.offset_angle_head.simple_test(merge_x[0]).cpu().numpy()
            if self.with_offset_angle_head
            else [None for _ in img_metas]
        )
        nadir_angle = (
            self.nadir_angle_head.simple_test(merge_x[0]).cpu().numpy()
            if self.with_nadir_angle_head
            else [None for _ in img_metas]
        )
        original_results = self.roi_head.simple_test(merge_x,
            x1,x2, proposal_list, img_metas, rescale=rescale)
        original_results = list(original_results)
        if len(original_results)>=5:
            roof_masks1 = original_results[1][0][0]
            offsets1 = original_results[3][0]
            footprint_masks1 = [self._apply_offset(m, -o) for m, o in zip(roof_masks1, offsets1)]
            roof_masks2 = original_results[2][0][0]
            offsets2 = original_results[4][0]
            if len(original_results)==5:# from merge
                original_results.append([None])
            disparity_offsets = original_results[5][0]
            footprint_masks2 = [self._apply_offset(m, -o) for m, o in zip(roof_masks2, offsets2)]
            footprint_mask = (np.array(footprint_masks1) + np.array(footprint_masks2)) / 2
            original_results.append([(footprint_mask > self.test_cfg.rcnn.mask_thr_binary).astype(bool)])
            original_results[1][0] = (np.array(roof_masks1) > self.test_cfg.rcnn.mask_thr_binary).astype(bool)
            original_results[2][0] = (np.array(roof_masks2) > self.test_cfg.rcnn.mask_thr_binary).astype(bool)
            original_results.append(offset_angle)
            original_results.append(nadir_angle)
        elif len(original_results)==4:# roi head of footprint out
            footprint_mask=[(np.array(original_results[1][0][0][0]) > self.test_cfg.rcnn.mask_thr_binary).astype(bool)]
            original_results=[original_results[0],[None],[None],original_results[2],original_results[3],[None],footprint_mask]
        return tuple(original_results)


    def _apply_offset(self,mask, offset):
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

    def show_result(
        self,
        img1,
        img2,
        result,
        score_thr=0.8,
        bbox_color="green",
        text_color="green",
        mask_color='blue',
        thickness=1,
        font_scale=0.5,
        win_name="",
        show=False,
        wait_time=0,
        out_file=None,
        annotation=None
    ):
        """

        Args:
            img:
            result: tuple[7] of
                        bbox_list[1] of array(n_obj,5)
                        roof1_list[1] of list[n_obj] of array[1024,1024]
                        roof2_list[1]  of list[n_obj] of array[1024,1024]
                        offset1_tuple[2] (array[n_obj,2],tensor[n_obj*4])
                        offset2_tuple[2] (array[n_obj,2],tensor[n_obj*4])
                        None*3
            score_thr:
            bbox_color:
            text_color:
            mask_color:
            thickness:
            font_scale:
            win_name:
            show:
            wait_time:
            out_file:
        """
        num_obj = 100
        # img = mmcv.imread(img)
        # img = img.copy()
        img1 = mmcv.bgr2rgb(img1)
        img2 = mmcv.bgr2rgb(img2)
        width, height = img1.shape[1], img1.shape[0]
        offset_angle = None
        bbox_result, roofs1, roofs2, offsets1, offsets2,disparity_offset,footprint_mask = result[:7]

        if bbox_result is not None:
            if len(bbox_result[0]) == 0:
                inds = []
            else:
                bbox_result = np.vstack(bbox_result)
                if bbox_result.shape[1] == 5:
                    scores = bbox_result[:, -1]
                    bbox_result = bbox_result[:, 0:-1]
                else:
                    scores = np.ones(len(bbox_result))
                w, h = bbox_result[:, 2] - bbox_result[:, 0], bbox_result[:, 3] - bbox_result[:, 1]
                area = w * h
                # valid_inds = np.argsort(area, axis=0)[::-1].squeeze()
                inds = np.where(np.bitwise_and(scores > score_thr, np.sqrt(area) > 20))[0]

        # if segm_result is not None:  # non empty
        #     segm_result = mmcv.concat_list(segm_result)
        roofs1 = roofs1[0]
        roofs2 = roofs2[0]
        footprint_mask = footprint_mask[0]
        EPS = 1e-2


        # fig = plt.figure(win_name, frameon=False)
        # plt.title(win_name)
        fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(17, 8), dpi=300)
        height, width = 8 * 300, 17 * 300
        canvas = fig.canvas
        dpi = fig.get_dpi()
        # add a small EPS to avoid precision lost due to matplotlib's truncation
        # (https://github.com/matplotlib/matplotlib/issues/15363)
        # fig.set_size_inches((width + EPS) / dpi, (height + EPS) / dpi)
        # remove white edges by set subplot margin
        plt.subplots_adjust(left=0, right=1, bottom=0, top=1)
        # ax = plt.gca()
        for ax, img_t, offsets, roofs in zip([ax1, ax2], [img1, img2], [offsets1, offsets2], [roofs1, roofs2]):
            ax.axis('off')
            ax.imshow(img_t)
            # for i in inds[:num_obj]:
            #     if bbox_result is not None:
            if roofs is not None:
                for i in range(len(roofs)):
                    if bbox_result is not None and i< len(bbox_result):
                        bbox = bbox_result[i]
                        ax.add_patch(
                            plt.Rectangle((bbox[0], bbox[1]), bbox[2] - bbox[0], bbox[3] - bbox[1], color="red",
                                          fill=False,
                                          linewidth=1))
                    offset = offsets[0][i]
                    contours = skimage.measure.find_contours(roofs[i], 0.5)
                    # contours_footprint = skimage.measure.find_contours(footprint_mask[i], 0.5)
                    if len(contours) > 0:
                        contours = contours[0][:, ::-1]
                        ax.plot(contours[:, 0], contours[:, 1], 'blue')
                    # if len(contours_footprint) > 0:
                    #     contours_footprint = contours_footprint[0][:, ::-1]
                    #     ax.plot(contours_footprint[:, 0], contours_footprint[:, 1], 'red')
                    if len(contours) > 0:
                        dot_offset = np.dot(contours, offset)
                        facade_point_id = np.argmin(dot_offset)
                        facade_point = contours[facade_point_id]
                    else:
                        facade_point = [bbox[0], bbox[1]]
                    ax.arrow(facade_point[0] - offset[0], facade_point[1] - offset[1], offset[0], offset[1], width=3,
                             color='blue', length_includes_head=True)
            for i in range(min(len(footprint_mask),len(offsets[0]))):
                contours_footprint = skimage.measure.find_contours(footprint_mask[i], 0.5)
                if len(contours_footprint) > 0:
                    contours_footprint = contours_footprint[0][:, ::-1]
                    ax.plot(contours_footprint[:, 0], contours_footprint[:, 1], 'red')
                    if offsets[0] is not None:
                        offset = offsets[0][i]
                        if roofs is None:
                            dot_offset = np.dot(contours_footprint, offset)
                            facade_point_id = np.argmin(dot_offset)
                            facade_point = contours_footprint[facade_point_id]
                        else:
                            facade_point = [bbox[0], bbox[1]]
                        ax.arrow(facade_point[0], facade_point[1], offset[0], offset[1], width=3,
                                 color='blue', length_includes_head=True)
        if annotation is not None:
            annotation_ = annotation.replace(',', '\n')
            plt.text(0, 0.8, annotation_, transform=ax.transAxes, fontsize=15)
        if show:
            plt.show()
        elif out_file is not None:
            stream, _ = canvas.print_to_buffer()
            buffer = np.frombuffer(stream, dtype='uint8')
            img_rgba = buffer.reshape(height, width, 4)
            rgb, alpha = np.split(img_rgba, [3], axis=2)
            img = rgb.astype('uint8')
            img = mmcv.rgb2bgr(img)
            mmcv.imwrite(img, out_file)
        plt.close()




