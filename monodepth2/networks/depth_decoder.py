# Copyright Niantic 2019. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

from __future__ import absolute_import, division, print_function

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict
from layers import *

# log-variance is clamped to this range for numerical stability in the NLL loss.
_LOG_VAR_MIN = -10.0
_LOG_VAR_MAX = 10.0


class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
        super(DepthDecoder, self).__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.upsample_mode = 'nearest'
        self.scales = scales

        self.num_ch_enc = num_ch_enc
        self.num_ch_dec = np.array([16, 32, 64, 128, 256])

        # decoder
        self.convs = OrderedDict()
        for i in range(4, -1, -1):
            # upconv_0
            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            # upconv_1
            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)

        for s in self.scales:
            self.convs[("dispconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)

        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}

        # decoder
        x = input_features[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)
            x = [upsample(x)]
            if self.use_skips and i > 0:
                x += [input_features[i - 1]]
            x = torch.cat(x, 1)
            x = self.convs[("upconv", i, 1)](x)
            if i in self.scales:
                self.outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))

        return self.outputs


class DepthUncertaintyDecoder(DepthDecoder):
    """Extends DepthDecoder with a parallel per-pixel log-variance (uncertainty) head.

    The uncertainty head predicts log(sigma^2) per pixel, clamped to
    [_LOG_VAR_MIN, _LOG_VAR_MAX] for numerical stability.  During training
    the log-variance is used to weight the photometric reprojection error via
    a Negative Log-Likelihood (NLL) formulation (Poggi et al., CVPR 2020):

        L = rho(error) * exp(-log_var) / 2  +  0.5 * log_var

    where rho is the per-pixel photometric reprojection error.  High
    uncertainty regions (large log_var) contribute less to the gradient,
    allowing the network to down-weight non-Lambertian / specular pixels.

    Optionally enables MC-Dropout at inference time (pass dropout=True and
    keep the module in training mode during multiple forward passes).
    """

    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1,
                 use_skips=True, dropout=False):
        super().__init__(num_ch_enc, scales, num_output_channels, use_skips)

        self.dropout_p = 0.2
        self.dropout_enabled = dropout

        # Parallel uncertainty output head per scale (shares decoder features
        # with dispconv — no additional encoder parameters).
        for s in self.scales:
            self.convs[("uncertconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)

        # Re-register so the new uncertconvs are tracked by nn.ModuleList
        self.decoder = nn.ModuleList(list(self.convs.values()))

    def forward(self, input_features):
        self.outputs = {}

        x = input_features[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)

            if self.dropout_enabled:
                x = F.dropout2d(x, p=self.dropout_p, training=True)

            x = [upsample(x)]
            if self.use_skips and i > 0:
                x += [input_features[i - 1]]
            x = torch.cat(x, 1)

            x = self.convs[("upconv", i, 1)](x)

            if self.dropout_enabled:
                x = F.dropout2d(x, p=self.dropout_p, training=True)

            if i in self.scales:
                self.outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))
                # Clamp log-variance for numerical stability in the NLL loss
                raw_uncert = self.convs[("uncertconv", i)](x)
                self.outputs[("uncert", i)] = torch.clamp(raw_uncert, _LOG_VAR_MIN, _LOG_VAR_MAX)

        return self.outputs
