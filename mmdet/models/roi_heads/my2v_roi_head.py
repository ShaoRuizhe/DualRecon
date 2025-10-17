# -*- encoding: utf-8 -*-

from abc import abstractmethod

import numpy as np
import torch

from mmdet.core import bbox2result, bbox2roi, roi2bbox
from .. import LoftRoIHead
from ..builder import HEADS, build_head, build_roi_extractor
from .standard_roi_head import StandardRoIHead
from .test_mixins import OffsetTestMixin


@HEADS.register_module()
class My2VRoIHead(LoftRoIHead):
    def __init__(self, para_offset_head=None, **kwargs):
        assert para_offset_head is not None
        super(My2VRoIHead, self).__init__(**kwargs)
        if para_offset_head is not None:
            self.offset_head = build_head(para_offset_head)

    def forward_train(
        self,
        merge_x,
        x1,
        x2,
        img_metas,
        proposal_list,
        gt_bboxes,
        gt_labels,
        gt_bboxes_ignore=None,
        gt_masks=None,
        gt_offsets=None,
    ):
        """
        Args:
            x (list[Tensor]): list of multi-level img features.

            img_metas (list[dict]): list of image info dict where each dict
                has: 'img_shape', 'scale_factor', 'flip', and may also contain
                'filename', 'ori_shape', 'pad_shape', and 'img_norm_cfg'.
                For details on the values of these keys see
                `mmdet/datasets/pipelines/formatting.py:Collect`.

            proposals (list[Tensors]): list of region proposals.

            gt_bboxes (list[Tensor]): each item are the truth boxes for each
                image in [tl_x, tl_y, br_x, br_y] format.

            gt_labels (list[Tensor]): class indices corresponding to each box

            gt_bboxes_ignore (None | list[Tensor]): specify which bounding
                boxes can be ignored when computing the loss.

            gt_masks (None | Tensor) : true segmentation masks for each box
                used if the architecture supports a segmentation task.

        Returns:
            dict[str, Tensor]: a dictionary of loss components
        """
        # assign gts and sample proposals
        if self.with_bbox or self.with_mask:
            num_imgs = len(img_metas)
            if gt_bboxes_ignore is None:
                gt_bboxes_ignore = [None for _ in range(num_imgs)]
            sampling_results = []
            for i in range(num_imgs):
                assign_result = self.bbox_assigner.assign(
                    proposal_list[i], gt_bboxes[i], gt_bboxes_ignore[i], gt_labels[i]
                )
                sampling_result = self.bbox_sampler.sample(
                    assign_result,
                    proposal_list[i],
                    gt_bboxes[i],
                    gt_labels[i],
                    feats=[lvl_feat[i][None] for lvl_feat in x],
                )
                sampling_results.append(sampling_result)

        losses = dict()
        # bbox head forward and loss
        if self.with_bbox:
            bbox_results = self._bbox_forward_train(
                merge_x, sampling_results, gt_bboxes, gt_labels, img_metas
            )
            losses.update(bbox_results["loss_bbox"])

        # mask head forward and loss
        if self.with_mask:
            mask1_results = self._mask_forward_train(
                x1, sampling_results, bbox_results["bbox_feats"], gt_masks, img_metas
            )
            mask2_results = self._mask_forward_train(
                x2, sampling_results, bbox_results["bbox_feats"], gt_masks, img_metas
            )
            # TODO: Support empty tensor input. #2280
            loss_mask=torch.tensor(0.,device=x1.device)
            if mask1_results["loss_mask"] is not None:
                loss_mask+=mask1_results["loss_mask"]
            if mask2_results["loss_mask"] is not None:
                loss_mask+=mask2_results["loss_mask"]
            if loss_mask>0:
                losses.update({"loss_mask": loss_mask})


        if self.with_offset:
            # print("mask_results['mask_pred']: ", mask_results['mask_pred'].shape)
            # print("mask_results['mask_targets']: ", mask_results['mask_targets'].shape)
            # print("bbox_results['bbox_feats']: ", bbox_results['bbox_feats'].shape)
            offset1_results = self._offset_forward_train(
                x1, sampling_results, bbox_results["bbox_feats"], gt_offsets, img_metas
            )
            offset2_results = self._offset_forward_train(
                x2, sampling_results, bbox_results["bbox_feats"], gt_offsets, img_metas
            )
            # TODO: Support empty tensor input. #2280
            loss_offset=torch.tensor(0.,device=x1.device)
            if mask1_results["loss_mask"] is not None:
                loss_offset+=offset1_results["loss_offset"]
            if mask2_results["loss_mask"] is not None:
                loss_offset+=offset2_results["loss_offset"]
            if loss_offset>0:
                losses.update({"loss_offset": loss_offset})

            para_offset_results=self._para_offset_forward_train(
                merge_x, sampling_results, bbox_results["bbox_feats"], gt_offsets, img_metas
            )
            losses.update({"loss_para_offset": para_offset_results["loss_offset"]})

        return losses

    def _para_offset_forward_train(self, x, sampling_results, bbox_feats, gt_offsets, img_metas):
        pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
        # if pos_rois.shape[0] == 0:
        #     return dict(loss_offset=None)
        offset_results = self._para_offset_forward(x, pos_rois)

        offset_targets = self.para_offset_head.get_targets(sampling_results, gt_offsets, self.train_cfg)

        loss_offset = self.para_offset_head.loss(offset_results["offset_pred"], offset_targets)

        offset_results.update(loss_offset=loss_offset, offset_targets=offset_targets)
        return offset_results

    def _para_offset_forward(self, x, rois=None, pos_inds=None, bbox_feats=None):
        assert (rois is not None) ^ (pos_inds is not None and bbox_feats is not None)
        if rois is not None:
            offset_feats = self.offset_roi_extractor(
                x[: self.offset_roi_extractor.num_inputs], rois
            )
        else:
            assert bbox_feats is not None
            offset_feats = bbox_feats[pos_inds]

        # self._show_offset_feat(rois, offset_feats)

        offset_pred = self.para_offset_head(offset_feats)
        offset_results = dict(offset_pred=offset_pred, offset_feats=offset_feats)
        return offset_results



    def simple_test(self, x, proposal_list, img_metas, proposals=None, rescale=False):
        """Test without augmentation."""
        assert self.with_bbox, "Bbox head must be implemented."

        det_bboxes, det_labels = self.simple_test_bboxes(
            x, img_metas, proposal_list, self.test_cfg, rescale=rescale
        )

        bbox_results = bbox2result(det_bboxes[0], det_labels[0], self.bbox_head.num_classes)
        # bbox_results = bbox2result(det_bboxes, det_labels,
        #                            self.bbox_head.num_classes)

        if self.with_mask:
            segm_results = self.simple_test_mask(
                x, img_metas, det_bboxes, det_labels, rescale=rescale
            )
            if self.with_vis_feat:
                offset_results = self.simple_test_offset_rotate_feature(
                    x, img_metas, det_bboxes, det_labels, rescale=rescale
                )
                return bbox_results, segm_results[0], offset_results, self.vis_featuremap
            else:
                offset_results = self.simple_test_offset(
                    x, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
                )
                return bbox_results, segm_results[0], offset_results
        else:
            offset_results = self.simple_test_offset(
                x, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
            )
            # offset_results = self.simple_test_offset(
            #     x, img_metas, det_bboxes, det_labels, rescale=rescale)

            return bbox_results, None, offset_results
