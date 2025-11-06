import numpy as np
import utils


def find_projection(pts2d, pts3d):
    """
    Computes camera projection matrix M that goes from world 3D coordinates
    to 2D image coordinates.

    [u v 1]^T === M [x y z 1]^T

    Where (u,v) are the 2D image coordinates and (x,y,z) are the world 3D
    coordinates

    Inputs:
    - pts2d: Numpy array of shape (N,2) giving 2D image coordinates
    - pts3d: Numpy array of shape (N,3) giving 3D world coordinates

    Returns:
    - M: Numpy array of shape (3,4)
    """
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    N = pts2d.shape[0]
    
    # Convert to homogeneous coordinates
    pts3d_homo = np.hstack([pts3d, np.ones((N, 1))])
    
    # Build the A matrix for the linear system A*m = 0
    A = np.zeros((2*N, 12))
    
    for i in range(N):
        X, Y, Z = pts3d[i]
        u, v = pts2d[i]
        
        # First equation: u_i = (M_00*X_i + M_01*Y_i + M_02*Z_i + M_03) / (M_20*X_i + M_21*Y_i + M_22*Z_i + M_23)
        A[2*i] = [X, Y, Z, 1, 0, 0, 0, 0, -u*X, -u*Y, -u*Z, -u]
        
        # Second equation: v_i = (M_10*X_i + M_11*Y_i + M_12*Z_i + M_13) / (M_20*X_i + M_21*Y_i + M_22*Z_i + M_23)
        A[2*i+1] = [0, 0, 0, 0, X, Y, Z, 1, -v*X, -v*Y, -v*Z, -v]
    
    # Solve using SVD
    U, S, Vt = np.linalg.svd(A)
    m = Vt[-1]  # Last row of Vt corresponds to smallest singular value
    
    M = m.reshape(3, 4)
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return M


def compute_distance(pts2d, pts3d):
    """
    use find_projection to find matrix M, then use M to compute the average 
    distance in the image plane (i.e., pixel locations) 
    between the homogeneous points M X_i and 2D image coordinates p_i

    Inputs:
    - pts2d: Numpy array of shape (N,2) giving 2D image coordinates
    - pts3d: Numpy array of shape (N,3) giving 3D world coordinates

    Returns:
    - float: a average distance you calculated (threshold is 0.01)
    """
    ###########################################################################
    # TODO: Your code here                                                    #
    ###########################################################################
    M = find_projection(pts2d, pts3d)
    
    # Convert 3D points to homogeneous coordinates
    N = pts3d.shape[0]
    pts3d_homo = np.hstack([pts3d, np.ones((N, 1))])
    
    # Project 3D points to 2D
    projected_homo = M @ pts3d_homo.T  # 3xN matrix
    
    # Convert from homogeneous to Cartesian coordinates
    projected_2d = np.zeros((N, 2))
    for i in range(N):
        x, y, w = projected_homo[:, i]
        projected_2d[i] = [x/w, y/w]
    
    # Calculate Euclidean distances
    distances = np.linalg.norm(projected_2d - pts2d, axis=1)
    average_distance = np.mean(distances)
    
    distance = average_distance
    ###########################################################################
    #                             END OF YOUR CODE                            #
    ###########################################################################
    return distance


if __name__ == '__main__':
    pts2d = np.loadtxt("task1/pts2d.txt")
    pts3d = np.loadtxt("task1/pts3d.txt")

    # Alternately, for some of the data, we provide pts1/pts1_3D, which you
    # can check your system on via
    """
    data = np.load("task23/ztrans/data.npz")
    pts2d = data['pts1']
    pts3d = data['pts1_3D']
    """
   
    # Calculate and print the projection matrix M
    M = find_projection(pts2d, pts3d)
    print("Projection Matrix M:")
    print(M)
    print("\n")
    
    foundDistance = compute_distance(pts2d, pts3d)
    print("Distance: %f" % foundDistance)