# Monodepth2 extended to estimate depth and uncertainty
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are
# available at https://github.com/nianticlabs/monodepth2/blob/master/LICENSE

from __future__ import absolute_import, division, print_function

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict
from monodepth2.layers import ConvBlock, Conv3x3, upsample

# log-variance is clamped to this range for numerical stability in the NLL loss.
_LOG_VAR_MIN = -10.0
_LOG_VAR_MAX = 10.0


class MyDataParallel(nn.DataParallel):
    def __getattr__(self, name):
        return getattr(self.module, name)


class DepthUncertaintyDecoder(nn.Module):
    """Depth decoder with a parallel per-pixel log-variance (uncertainty) head.

    Predicts disparity (depth) and log(sigma^2) per pixel.  The uncertainty
    output is clamped to [_LOG_VAR_MIN, _LOG_VAR_MAX] for numerical stability.

    Used at inference time by generate_maps.py and booster_generate_maps*.py.
    The matching training-time decoder lives in monodepth2/networks/depth_decoder.py.

    Args:
        uncert:   Enable the uncertainty output heads.
        dropout:  Enable MC-Dropout (p=0.2) for epistemic uncertainty estimation.
                  Keep the module in .train() mode during multiple forward passes.
    """

    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1,
                 use_skips=True, uncert=False, dropout=False):
        super(DepthUncertaintyDecoder, self).__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.upsample_mode = 'nearest'
        self.scales = scales

        self.p = 0.2
        self.uncert = uncert
        self.dropout = dropout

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
            if self.uncert:
                self.convs[("uncertconv", s)] = Conv3x3(
                    self.num_ch_dec[s], self.num_output_channels)

        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}

        # decoder
        x = input_features[-1]
        for i in range(4, -1, -1):
            x = self.convs[("upconv", i, 0)](x)

            if self.dropout:
                x = F.dropout2d(x, p=self.p, training=True)

            x = [upsample(x)]
            if self.use_skips and i > 0:
                x += [input_features[i - 1]]
            x = torch.cat(x, 1)

            x = self.convs[("upconv", i, 1)](x)

            if self.dropout:
                x = F.dropout2d(x, p=self.p, training=True)

            if i in self.scales:
                self.outputs[("dispconv", i)] = self.convs[("dispconv", i)]
                self.outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))

                if self.uncert:
                    raw_uncert = self.convs[("uncertconv", i)](x)
                    # Clamp log-variance for numerical stability in the NLL loss
                    self.outputs[("uncert", i)] = torch.clamp(
                        raw_uncert, _LOG_VAR_MIN, _LOG_VAR_MAX)

        return self.outputs
