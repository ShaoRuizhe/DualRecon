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
class Loft2VRoIHead2VfromMerge(LoftRoIHead):


    def _offset_forward_train00(self, x, sampling_results, bbox_feats, gt_offsets1,gt_offsets2, img_metas):
        pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
        # if pos_rois.shape[0] == 0:
        #     return dict(loss_offset=None)
        offset_results = self._offset_forward(x, pos_rois)

        offset_targets1 = self.offset_head.get_targets(sampling_results, gt_offsets1, self.train_cfg)
        offset_targets2 = self.offset_head.get_targets(sampling_results, gt_offsets2, self.train_cfg)

        loss_offset1 = self.offset_head.loss(offset_results["offset_pred"][:,:2], offset_targets1)
        loss_offset2 = self.offset_head.loss(offset_results["offset_pred"][:,2:], offset_targets2)

        offset_results.update(loss_offset1=loss_offset1, loss_offset2=loss_offset2, offset_targets1=offset_targets1,offset_targets2=offset_targets2)
        return offset_results


    def _mask_forward_train(self, x, sampling_results, bbox_feats, gt_masks1,gt_masks2, img_metas,img=None):
        """Run forward function and calculate loss for mask head in
        training."""
        if not self.share_roi_extractor:
            pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
            mask_results = self._mask_forward(x, pos_rois)
        else:
            pos_inds = []
            device = bbox_feats.device
            for res in sampling_results:
                pos_inds.append(
                    torch.ones(res.pos_bboxes.shape[0], device=device, dtype=torch.uint8)
                )
                pos_inds.append(
                    torch.zeros(res.neg_bboxes.shape[0], device=device, dtype=torch.uint8)
                )
            pos_inds = torch.cat(pos_inds)
            mask_results = self._mask_forward(x, pos_inds=pos_inds, bbox_feats=bbox_feats)

        mask1_targets = self.mask_head.get_targets(sampling_results, gt_masks1, self.train_cfg)
        mask2_targets = self.mask_head.get_targets(sampling_results, gt_masks2, self.train_cfg)
        pos_labels = torch.cat([res.pos_gt_labels for res in sampling_results])
        loss_mask1 = self.mask_head.loss(mask_results["mask_pred"][:,:1], mask1_targets, pos_labels)
        loss_mask2 = self.mask_head.loss(mask_results["mask_pred"][:,1:], mask2_targets, pos_labels)


        # import matplotlib.pyplot as plt
        # # plt.imshow(gt_masks[0].masks.sum(0))
        # # plt.show()
        # i = 1
        # plt.figure(figsize=(10, 8), dpi=150, frameon=False)
        # plt.imshow(img[0].permute(1, 2, 0).cpu() / 2 + 0.5)
        # plt.imshow(gt_masks[0].masks.sum(0))
        # pos_bbox = sampling_results[0].pos_bboxes[i].cpu().numpy()
        # ax = plt.gca()
        # ax.add_patch(
        #     plt.Rectangle((pos_bbox[0], pos_bbox[1]), pos_bbox[2] - pos_bbox[0], pos_bbox[3] - pos_bbox[1], color='red',
        #                   fill=False, linewidth=1))
        # plt.show()
        # plt.imshow(mask_targets[i].cpu())
        # plt.show()

        mask_results.update(loss_mask1=loss_mask1, loss_mask2=loss_mask2, mask1_targets=mask1_targets, mask2_targets=mask2_targets)
        return mask_results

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
            mask_results = self._mask_forward_train(
                merge_x, sampling_results, bbox_results["bbox_feats"], gt_roof1_masks,gt_roof2_masks, img_metas,img
            )
            # TODO: Support empty tensor input. #2280
            if mask_results["loss_mask1"] is not None:
                losses.update(dict(loss_mask1=mask_results["loss_mask1"]["loss_mask"],loss_mask2=mask_results["loss_mask2"]["loss_mask"]))

        if self.with_offset:
            # offset_results = self._offset_forward_train(
            #     merge_x, sampling_results, bbox_results["bbox_feats"], gt_offsets1,gt_offsets2, img_metas
            # )
            # 1 offest test
            offset_results = self._offset_forward_train(
                merge_x, sampling_results, bbox_results["bbox_feats"], gt_offsets1, img_metas
            )

            # TODO: Support empty tensor input. #2280
            if offset_results.get("loss_offset1") is not None:
                losses.update(dict(loss_offset1=offset_results["loss_offset1"]["loss_offset"]))
            if offset_results.get("loss_offset2")is not None:
                losses.update(dict(loss_offset2=offset_results["loss_offset2"]["loss_offset"]))
            if offset_results.get("loss_offset")is not None:
                losses.update(dict(loss_offset=offset_results["loss_offset"]["loss_offset"]))
        return losses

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

        segm_results_intensity = self.simple_test_mask(
            merge_x, img_metas, det_bboxes, det_labels, rescale=rescale
        )
        segm1_results_intensity,segm2_results_intensity=segm_results_intensity[0][0][0],segm_results_intensity[0][0][1]
        offset_results = self.simple_test_offset(
            merge_x, img_metas, det_bboxes[0], det_labels[0], rescale=rescale
        )
        # offset1_results,offset2_results=offset_results[0][0],offset_results[0][1]
        offset1_results,offset2_results=offset_results[0][:,:2],offset_results[0][:,2:]
        return bbox_results, [[segm1_results_intensity]],[[segm2_results_intensity]],  [offset1_results], [offset2_results]