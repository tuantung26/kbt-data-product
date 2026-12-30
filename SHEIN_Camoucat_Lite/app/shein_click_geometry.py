"""Checked mappings and foreground-interior points for visual click experiments."""
import cv2
import numpy as np
import math


def interior_point(mask):
    binary=np.uint8(mask>0)*255
    if binary.ndim!=2 or not np.any(binary):
        raise ValueError('Empty foreground mask')
    # Add zero borders so a completely filled crop still has a finite edge.
    padded=np.pad(binary,1)
    distance=cv2.distanceTransform(padded,cv2.DIST_L2,5)[1:-1,1:-1]
    y,x=np.unravel_index(np.argmax(distance),distance.shape)
    if binary[y,x]==0 or distance[y,x]<1:
        raise ValueError('No safe interior foreground pixel')
    return {'x':int(x),'y':int(y),'edge_clearance_px':float(distance[y,x])}


def screenshot_to_css(point,png_size,css_box):
    width,height=png_size
    x,y=float(point['x']),float(point['y'])
    values=[width,height,x,y]+[css_box[k] for k in ('x','y','width','height')]
    if not all(math.isfinite(v) for v in values):
        raise ValueError('Non-finite image or CSS coordinates')
    if width<=0 or height<=0 or not (0<=x<width and 0<=y<height):
        raise ValueError('Screenshot point outside image')
    if css_box['width']<=0 or css_box['height']<=0:
        raise ValueError('CSS image has no visible area')
    return {'x':css_box['x']+x*css_box['width']/width,
            'y':css_box['y']+y*css_box['height']/height}


def require_stable_box(before,after,tolerance=.5):
    if not before or not after:
        raise ValueError('Image disappeared before click')
    for key in ('x','y','width','height'):
        if not math.isfinite(after[key]) or abs(before[key]-after[key])>tolerance:
            raise ValueError('Image moved or resized before click')
    return True


def screenshot_pixel_to_css(point,png_size,css_box):
    """Click the center of an array-indexed pixel rather than its upper edge."""
    x,y=point['x'],point['y']
    if not float(x).is_integer() or not float(y).is_integer():
        raise ValueError('Pixel indices must be integers')
    return screenshot_to_css({'x':x+.5,'y':y+.5},png_size,css_box)


def validate_component_point(component):
    x0,y0,width,height=component['box'];point=component['click_point']
    x,y=round(point[0]-x0),round(point[1]-y0)
    mask=component['mask']
    if not (0<=x<width and 0<=y<height and mask[y,x]>0):
        raise ValueError('Proposed point misses segmented foreground')
    return True
