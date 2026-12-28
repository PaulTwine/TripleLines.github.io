import numpy as np
import matplotlib.pyplot as plt
import LatticeDefinitions as ld
import GeometryFunctions as gf
import GeneralLattice as gl
import LAMMPSTool as LT
import sys
from mpl_toolkits.mplot3d import Axes3D
import copy as cp
import pickle
# from scipy import signal
# from scipy import spatial
from scipy import optimize
# from scipy import interpolate
from matplotlib import animation
import MiscFunctions as mf
from sklearn.cluster import DBSCAN
from sklearn.neighbors import KDTree
from scipy.interpolate import splprep, splev
from scipy.interpolate import make_smoothing_spline
import os
fig = plt.figure()
#ax = fig.add_subplot(projection='3d')
a = 4.05
lst_kappa = []

with open('/home/paul-twine/Dropbox/PhDThesis Data Files/dct7_7_49TJAll', 'rb') as f:
    dct7_7_49Points = pickle.load(f)

arr_cell_vectors = dct7_7_49Points['450,005'].GetCellVectors()
arr_cell_vectors[2] = 10*arr_cell_vectors[2]
arr_timesteps = range(0,10100,100) 
with open('/home/paul-twine/Dropbox/PhDThesis Data Files/dct7749L.dct', 'rb') as f:
    dct7_7_49PointsL = pickle.load(f)
for t in range(4):
    lst_kappa = []
    for s in arr_timesteps:
        arr_pts = dct7_7_49PointsL[t][s]
        arr_x_y_mean = np.mean(arr_pts, axis=0)
        arr_out = gf.PeriodicShiftAllCloser(arr_x_y_mean,arr_pts,arr_cell_vectors,np.linalg.inv(arr_cell_vectors),['pp','pp','ff']) 
        arr_out = gf.MergeTooCloseAtoms(arr_out, arr_cell_vectors,0.5)
        obj_dbscan = DBSCAN(eps=2.0).fit(arr_out)
        arr_labels = obj_dbscan.labels_
        arr_rows = np.where(arr_labels >=0)[0]
        arr_out = arr_out[arr_rows]
        x,y,z = np.transpose(arr_out)
        tck,u = splprep([x,y,z], s=0, k=3)
        u_fine = np.linspace(0,1,30)
        xs,ys,zs = splev(u_fine,tck)
        #arr_x_y_mean = np.mean(np.array([xs,ys]),axis=1)
        #arr_x_y = np.zeros([len(xs),2])
        #arr_x_y[:,0] =xs
        #arr_x_y[:,1] = ys
        arr_rows = np.argsort(zs)
        #ax.plot3D(xs[arr_rows],ys[arr_rows],zs[arr_rows])
        #ax.axis('equal')
        #plt.show()
        arr_out = np.zeros([len(xs),2])
        arr_out[:,0] = xs
        arr_out[:,1] = ys
        arr_out = np.round(arr_out,3)
        arr_out_mean = np.mean(arr_out,axis=0)
        flt_kappa = np.std(np.linalg.norm(arr_out-arr_out_mean,axis=0))
        lst_kappa.append(flt_kappa)
        #ax.scatter3D(xs,ys,zs)
        #ax.scatter3D(*tuple(zip(*dct21_21_49Points[t][s])))
    plt.plot(lst_kappa)
    plt.show()

