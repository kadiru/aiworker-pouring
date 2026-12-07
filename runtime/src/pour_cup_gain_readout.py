"""Cup-color change between a dry-flow reference and the current tilt frame."""
import numpy as np


def color_features(crop):
    # The calibrated 48 px cup crop puts the rim at row 12 and base at 32.
    rgb = np.asarray(crop, dtype=np.float32)[8:38, 8:40]/255.
    red = rgb[:,:,0] - .5*(rgb[:,:,1]+rgb[:,:,2])
    return red.reshape(6, 5, 4, 8).mean(axis=(1,3)).ravel()


class CupGainReadout:
    def __init__(self, coefficients):
        self.weights = np.asarray(coefficients)
        self.reference = None
        self.gain = 0.

    def observe(self, front, rear, tilt):
        if tilt < 120.:
            return self.gain
        color = np.concatenate((color_features(front), color_features(rear)))
        if self.reference is None:
            self.reference = color
        self.gain = .7*self.gain + .3*float(self.weights @ (color-self.reference))
        return self.gain
