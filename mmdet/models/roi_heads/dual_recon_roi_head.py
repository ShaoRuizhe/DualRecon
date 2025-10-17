# -*- encoding: utf-8 -*-

from abc import abstractmethod

import numpy as np
import torch

from mmdet.core import bbox2result, bbox2roi, roi2bbox
from mmdet.models.roi_heads import LoftRoIHead
from ..builder import HEADS, build_head, build_roi_extractor
from .standard_roi_head import StandardRoIHead
from .test_mixins import OffsetTestMixin


@HEADS.register_module()
class DualReconRoIHead(LoftRoIHead):
    def __init__(self,para_offset_head=None, **kwargs):
        assert para_offset_head is not None
        super(DualReconRoIHead, self).__init__(**kwargs)
        self.para_offset_head = build_head(para_offset_head)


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
        gt_roof1_masks=None,
        gt_roof2_masks=None,
        gt_offsets1=None,
        gt_offsets2=None,
        gt_disparity_offsets=None,
            img=None,
        *args,
        **kwargs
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
                    feats=[lvl_feat[i][None] for lvl_feat in merge_x],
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
                x1, sampling_results, bbox_results["bbox_feats"], gt_roof1_masks, img_metas,img
            )
            # TODO: Support empty tensor input. #2280
            if mask1_results["loss_mask"] is not None:
                losses.update(dict(loss_mask1=mask1_results["loss_mask"]["loss_mask"]))

            mask2_results = self._mask_forward_train(
                x2, sampling_results, bbox_results["bbox_feats"], gt_roof2_masks, img_metas
            )
            if mask2_results["loss_mask"] is not None:
                losses.update(dict(loss_mask2=mask2_results["loss_mask"]["loss_mask"]))

        if self.with_offset:
            offset1_results = self._offset_forward_train(
                x1, sampling_results, bbox_results["bbox_feats"], gt_offsets1, img_metas
            )
            offset2_results = self._offset_forward_train(
                x2, sampling_results, bbox_results["bbox_feats"], gt_offsets2, img_metas
            )
            offset_disparity_results = self._disparity_offset_forward_train(
                merge_x, sampling_results, bbox_results["bbox_feats"], gt_disparity_offsets, img_metas
            )
            # TODO: Support empty tensor input. #2280
            if offset1_results["loss_offset"] is not None:
                losses.update(dict(loss_offset1=offset1_results["loss_offset"]["loss_offset"]))
            if offset2_results["loss_offset"] is not None:
                losses.update(dict(loss_offset2=offset2_results["loss_offset"]["loss_offset"]))
            if offset_disparity_results["loss_offset"] is not None:
                losses.update(dict(loss_disparity_offset=offset_disparity_results["loss_offset"]["loss_offset"]))
        return losses

    def _disparity_offset_forward_train(self, x, sampling_results, bbox_feats, gt_disparity_offsets, img_metas):
        pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
        # if pos_rois.shape[0] == 0:
        #     return dict(loss_offset=None)
        offset_results = self._disparity_offset_forward(x, pos_rois)

        offset_targets = self.offset_head.get_targets(sampling_results, gt_disparity_offsets, self.train_cfg)

        loss_offset = self.offset_head.loss(offset_results["offset_pred"], offset_targets)

        offset_results.update(loss_offset=loss_offset, offset_targets=offset_targets)
        return offset_results

    def simple_test_disparity_offset(self, x, img_metas, det_bboxes, det_labels, rescale=False):
        # image shape of the first image in the batch (only one)
        ori_shape = img_metas[0]["ori_shape"]
        scale_factor = img_metas[0]["scale_factor"]
        if det_bboxes.shape[0] == 0:
            offset_result = [[] for _ in range(2)]
            offset_pred=torch.zeros((0,2),device=det_bboxes.device,dtype=det_bboxes.dtype)
        else:
            # if det_bboxes is rescaled to the original image size, we need to
            # rescale it back to the testing scale to obtain RoIs.
            if rescale and not isinstance(scale_factor, float):
                scale_factor = torch.from_numpy(scale_factor).to(det_bboxes.device)
            _bboxes = det_bboxes[:, :4] * scale_factor if rescale else det_bboxes
            offset_rois = bbox2roi([_bboxes])
            offset_feats = self.offset_roi_extractor(
                x[: len(self.offset_roi_extractor.featmap_strides)], offset_rois
            )

            offset_pred = self.para_offset_head(offset_feats)
            offset_result = self.para_offset_head.get_offsets(
                offset_pred, _bboxes, scale_factor, rescale
            )
        return offset_result, offset_pred

    def _disparity_offset_forward(self, x, rois=None, pos_inds=None, bbox_feats=None):
        assert (rois is not None) ^ (pos_inds is not None and bbox_feats is not None)
        if rois is not None:
            offset_feats = self.offset_roi_extractor(
                x[: self.offset_roi_extractor.num_inputs], rois
            )
        else:
            assert bbox_feats is not None
            offset_feats = bbox_feats[pos_inds]

        offset_pred = self.para_offset_head(offset_feats)
        offset_results = dict(offset_pred=offset_pred, offset_feats=offset_feats)
        return offset_results

    def simple_test(self, merge_x,
                    x1,
                    x2, proposal_list, img_metas, proposals=None, rescale=False):
        """Test without augmentation."""
        assert self.with_bbox, "Bbox head must be implemented."

        det_bboxes, det_labels = self.simple_test_bboxes(
            merge_x, img_metas, proposal_list, self.test_cfg, rescale=rescale
        )

        bbox_results = bbox2result(det_bboxes[0], det_labels[0], self.bbox_head.num_classes)
        # bbox_results = bbox2result(det_bboxes, det_labels,
        #                            self.bbox_head.num_classes)

        if self.with_mask:
            segm1_results_intensity = self.simple_test_mask(
                x1, img_metas, det_bboxes, det_labels, rescale=rescale
            )
            segm2_results_intensity = self.simple_test_mask(
                x2, img_metas, det_bboxes, det_labels, rescale=rescale
            )
            if self.with_vis_feat:
                offset1_results = self.simple_test_offset_rotate_feature(
                    x1, img_metas, det_bboxes, det_labels, rescale=rescale
                )
                offset2_results = self.simple_test_offset_rotate_feature(
                    x2, img_metas, det_bboxes, det_labels, rescale=rescale
                )
                return bbox_results, segm1_results[0],segm2_results[0],  offset1_results, offset2_results,self.vis_featuremap
            else:
                offset1_results = self.simple_test_offset(
                    x1, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
                )
                offset2_results = self.simple_test_offset(
                    x2, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
                )
                disparity_offset_results = self.simple_test_disparity_offset(
                    merge_x, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
                )
                return bbox_results, segm1_results_intensity[0],segm2_results_intensity[0],  offset1_results, offset2_results,disparity_offset_results
        else:
            offset1_results = self.simple_test_offset(
                x1, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
            )
            offset2_results = self.simple_test_offset(
                x2, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
            )
            # offset_results = self.simple_test_offset(
            #     x, img_metas, det_bboxes, det_labels, rescale=rescale)

            return bbox_results, None, offset1_results,offset2_results
