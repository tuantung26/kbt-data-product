"""Conservative geometry gates, separate from recognition confidence."""
import math


def assess_localization(targets,reference_count,image_size):
    width,height=image_size
    reasons=[]
    if not 2<=reference_count<=5:reasons.append('unsupported_reference_count')
    if len(targets)!=reference_count:reasons.append('component_count_mismatch')
    points=[]
    for target in targets:
        x,y,w,h=target['box'];px,py=target['click_point']
        if not all(math.isfinite(v) for v in [x,y,w,h,px,py]):
            reasons.append('non_finite_geometry');continue
        if x<=1 or y<=1 or x+w>=width-1 or y+h>=height-1:
            reasons.append('component_touches_image_edge')
        if not (x<=px<x+w and y<=py<y+h):reasons.append('point_outside_component_box')
        if target.get('click_clearance_px',0)<2:
            reasons.append('insufficient_foreground_clearance')
        if any(math.hypot(px-qx,py-qy)<18 for qx,qy in points):reasons.append('near_duplicate_clicks')
        points.append((px,py))
    return {'eligible_for_further_review':not reasons,'reasons':sorted(set(reasons)),
            'guarantees_semantic_localization':False}
