"""Fit pair 07's coarse detector and test small weight updates on native, shifted and erased starts."""
import sys
from fit_wide_mixed_r30_bottles import CUP,HISTORY,PARENT,STUDY
sys.path.insert(0,str(STUDY/"src"))
import pour_cup_outline
from fit_wide_mixed_r28_cup import calibrate

if __name__=="__main__":
    calibrate(CUP,STUDY,PARENT,("27b",28,29),HISTORY,26112937)
