# ARCHIVED scratch script from the 2026 reset; does not run as is.
# Second half of the old vir/images.py (its pi tick formatter is now
# vt.multiple_formatter). Loads files from one computer and uses undefined
# sinoT1, sinoT2 and the old vt.CreateImage (now vt.plot_image).

import numpy as np

import vt

p1 = np.load('/Users/pvargas21/Desktop/Wobble/wobble_phantom1.npy')
p2 = np.load('/Users/pvargas21/Desktop/Wobble/wobble_phantom2.npy')

sP1 = np.load('/Users/pvargas21/Desktop/Wobble/sinoP1.npy')


            

nAngs, nRows, nCols = sP1.shape
            


vt.CreateImage(sinoT2[0,:,:], title='Projection View 0',\
           xtitle='Detector Cols',ytitle='Projection Angls $\\frac{1}{2\pi}$ ',\
           coords=(-128,128,0,nAngs),aspect=1)

vt.CreateImage(sinoT1[:,128,:], title='Sinogram Row: 128',\
           xtitle='Detector Cols',ytitle='Projection Angls $\\frac{1}{2\pi}$ ',\
           coords=(-128,128,0,nAngs),aspect=1)
