"""Projection/sign checks on existing labelled scene landmarks, no scene edits."""
import numpy as np


def compare_landmarks(landmarks,minimum_separation=8.):
    accepted=[]
    for axis in (0,1):
        candidates=[]
        for i,a in enumerate(landmarks):
            for b in landmarks[i+1:]:
                predicted=b['predicted'][axis]-a['predicted'][axis]
                measured=b['measured'][axis]-a['measured'][axis]
                if abs(predicted)>=minimum_separation and abs(measured)>=minimum_separation:
                    candidates.append((abs(predicted),a,b,predicted,measured))
        if not candidates:raise ValueError('CAMERA_ORIENTATION_UNQUALIFIED: insufficient unambiguous existing landmarks')
        _,a,b,predicted,measured=max(candidates,key=lambda x:(x[0],x[1]['name'],x[2]['name']))
        if np.sign(predicted)!=np.sign(measured):raise ValueError('CAMERA_ORIENTATION_UNQUALIFIED: projection/image direction differs')
        accepted.append(dict(axis='column_right' if axis==0 else 'row_opengl_up',landmark_a=a['name'],landmark_b=b['name'],predicted_delta=float(predicted),measured_delta=float(measured)))
    return accepted


def project(point,camera_position,camera_rotation,fovy,width=84,height=84):
    xyz=np.asarray(camera_rotation).reshape(3,3).T@(np.asarray(point)-camera_position)
    depth=-float(xyz[2])
    if depth<=0:raise ValueError('Landmark behind camera')
    focal=.5*height/np.tan(np.deg2rad(float(fovy))/2)
    return np.array([width*.5+xyz[0]/depth*focal,height*.5+xyz[1]/depth*focal])
