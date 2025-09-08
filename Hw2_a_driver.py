from robodk import robolink, robomath

import cv2
import numpy as np

# def identify_bin_locations(image_path, given_marker_by_user, bin_locations):
#     image = cv2.imread(image_path)
#     if image is None:
#         raise ValueError(f"Image not found at: {image_path}")
#     frame = image.copy()
    
#     # Define ArUco dictionary and detection parameters
#     aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
#     params = cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco, 'DetectorParameters_create') else cv2.aruco.DetectorParameters()
    
#     # Convert image to grayscale
#     gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
#     font = cv2.FONT_HERSHEY_SIMPLEX

#     # Detect markers in the image
#     corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
#     if ids is not None:
#         cv2.aruco.drawDetectedMarkers(frame, corners)
#         for i, marker_id in enumerate(ids):
#             center = np.mean(corners[i][0], axis=0)
#             cv2.putText(frame, f"Id: {int(marker_id[0])}", tuple(center.astype(int)),
#                         font, 1, (0, 255, 0), 2, cv2.LINE_AA)

#     cv2.imshow('frame', frame)
#     cv2.waitKey(0)
#     cv2.destroyAllWindows()

#     if ids is None or len(ids) == 0:
#         raise ValueError("No ArUco markers detected in the image.")

#     compared_markers = []
#     for i, marker_id in enumerate(ids):
#         m_id = int(marker_id[0])
#         if m_id in given_marker_by_user:   #compares with the input marker array
#             center = np.mean(corners[i][0], axis=0)  #takes out center of each marker
#             compared_markers.append((m_id, center))
#     if not compared_markers:
#         raise ValueError("None of the provided marker IDs were detected.")
    
#     # sorted_markers = sorted(compared_markers, key=lambda center: (center[1][1], center[1][0]))                            
#     # sorted_bin_locations = sorted(bin_locations, key=lambda loc: (loc[1], loc[0]), reverse=True)   #sorts bin locations according to the marker centers
#     # if len(sorted_markers) != len(sorted_bin_locations):
#     #     raise ValueError("Number of compared markers does not match the number of provided bin locations.")


#     # mapping_list = {}                       
#     # for i, (m_id, _) in enumerate(sorted_markers):                      #maps each marker to their respective bin
#     #     mapping_list[m_id] = sorted_bin_locations[i]

#     # return mapping_list
#         # 1) Unpack into parallel lists/arrays
#     # 4) Sort detected markers top→bottom, then right→left

import cv2
import numpy as np

import cv2
import numpy as np

import cv2
import numpy as np

def identify_bin_locations(image_path, given_marker_by_user, bin_locations):
    # 1) load & detect
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Image not found: {image_path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    frame = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco, 'DetectorParameters_create') else cv2.aruco.DetectorParameters()
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)

    if ids is None:
        raise ValueError("No ArUco markers detected")
    ids = ids.flatten()
    

    for i, marker_id in enumerate(ids):
        center2 = np.mean(corners[i][0], axis=0)
        # drop the [0] — marker_id is already the ID
        cv2.putText(frame,
                    f"Id: {int(marker_id)}",
                    tuple(center2.astype(int)),
                    font, 1, (0,255,0), 2, cv2.LINE_AA)
        
    cv2.imshow('frame', frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    cv2.imwrite('ARUCO_marked.png', frame )
   

    # 2) filter to only the IDs you care about
    valid_idxs = [i for i, mid in enumerate(ids) if mid in given_marker_by_user]
    if not valid_idxs:
        raise ValueError("None of the requested marker IDs were found")

    # 3) extract each marker's center pixel (x,y) instead of 0th corner
    pixel_points = []
    for idx in valid_idxs:
        mid    = int(ids[idx])
        center = np.mean(corners[idx][0], axis=0)
        x, y   = float(center[0]), float(center[1])
        pixel_points.append((mid, x, y))

    # 4) split into top-two & bottom-two by ascending y
    pixel_points.sort(key=lambda t: t[2])
    top_bins    = pixel_points[:2]
    bottom_bins = pixel_points[2:]

    # order each row by ascending x → (left, right)
    right_top,  left_top  = sorted(top_bins,    key=lambda t: t[1])
    right_bot,  left_bot  = sorted(bottom_bins, key=lambda t: t[1])

    # 5) determine which bin_locations correspond to each world-frame corner
    xs = [loc[0] for loc in bin_locations]
    ys = [loc[1] for loc in bin_locations]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def find_bin(xw, yw):
        for loc in bin_locations:
            if loc[0] == xw and loc[1] == yw:
                return loc
        raise ValueError(f"No bin at ({xw}, {yw})")

    bins = {
        'top_left':     find_bin(min_x, max_y),
        'top_right':    find_bin(max_x, max_y),
        'bottom_left':  find_bin(min_x, min_y),
        'bottom_right': find_bin(max_x, min_y),
    }

    # 6) map each marker-ID to its matched bin
    mapping_list = {}
    mapping_list[left_top[0]]   = bins['top_left']
    mapping_list[right_top[0]]  = bins['top_right']
    mapping_list[left_bot[0]]   = bins['bottom_left']
    mapping_list[right_bot[0]]  = bins['bottom_right']

    return mapping_list




def poseEstimation(image5_path, ID_no):
    h3B_image = cv2.imread(image5_path)
    assert  h3B_image is not None, "image not found"
    # Choose Aruco Dictionary, e.g. 4x4 or 5x5.  See https://calib.io/pages/camera-calibration-pattern-generator
    aruco_dict = aruco_dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    parameters = cv2.aruco.DetectorParameters()
    font = cv2.FONT_HERSHEY_COMPLEX  # Font for displaying text(below)
    camera_matrix = np.load('cameraMatrix_RobotiqWristCam_640x480.npy')
    dist_coeffs = np.load('distCoeffs_RobotiqWristCam_640x480.npy')
    # camera_matrix = np.array([ [666.1587209051977, 0.0, 314.3743381031827],
    #                            [0.0, 663.0056540578997, 242.4330640690749],
    #                            [0.0, 0.0, 1.0]])

    # dist_coeffs = np.array([0.1767512926748398, -1.112191131510755,
    #                       -0.002298693764898058, -0.006839192530929239,
    #                        2.585175488403379])



    frame = h3B_image.copy()
    gray_aruco = cv2.cvtColor(h3B_image, cv2.COLOR_BGR2GRAY)
    corners, ids, rejectedImgPoints = cv2.aruco.detectMarkers(gray_aruco, aruco_dict, parameters=parameters)

    
# detect marker corners then estimate their pose and get the homogeneous matrix
    if ids is not None:
        for i, marker_id in enumerate(ids):
            if marker_id[0] == ID_no:
                cv2.aruco.drawDetectedMarkers(frame, [corners[i]], borderColor=(0, 255, 0))
                print(f"Marker ID = {marker_id[0]}")
                print(f"Pixel Location: {corners[i][0][0]}")                             
                # cv2.imshow("ref:",frame)
                # cv2.waitKey(0)
                # cv2.destroyAllWindows()


                rvec, tvec, _ = cv2.aruco.estimatePoseSingleMarkers(corners[i], 50, camera_matrix, dist_coeffs)
                rvec = rvec[0]
                rotation_matrix, jacobian = cv2.Rodrigues(rvec)
                tvec_mm = tvec[0]  # NOTE: extract translation vector
                homogeneous_matrix = np.concatenate((np.concatenate((rotation_matrix, tvec_mm.reshape(3,1)), axis=1), np.array([[0,0,0,1]])), axis=0)  # NOTE: assemble 4x4 pose matrix using np.concatenate
                 
                return homogeneous_matrix  # NOTE: return the pose matrix 
            
def final_pose_estimation(marker_7_pose, mapping_list):   
    
    marker_7_pose = robomath.Mat(marker_7_pose.tolist())

    # #get z form marker_7_pose
    tmat       = marker_7_pose.translationPose()   # 4×4 matrix
    # marker_z   = tmat[2,3] 


    aruco_correction = robomath.invH(tmat)
    reference_pose = robomath.Pose(-425.0, -300.0, 400, -180, 0, 180)
    corrected_reference_pose = aruco_correction*reference_pose

    
    corrected_reference_pose[2,3] = 400


    print("The corrected reference pose:", corrected_reference_pose)
    final_bin_poses = {}
    for marker_id in mapping_list:
        relative_translation = mapping_list[marker_id]
        bin_translation = robomath.transl(relative_translation)  
        final_pose = corrected_reference_pose * bin_translation
        final_bin_poses[marker_id] = final_pose
        print(f"Final pose for marker {marker_id}:")
        print(final_pose)
    return corrected_reference_pose, aruco_correction

def final_pose_estimation_without_bins(marker_7_pose):   
    
    marker_7_pose = robomath.Mat(marker_7_pose.tolist())

    # #get z form marker_7_pose
    tmat       = marker_7_pose.translationPose()   # 4×4 matrix
    # marker_z   = tmat[2,3] 


    aruco_correction = robomath.invH(tmat)
    reference_pose = robomath.Pose(-425.0, -300.0, 400, -180, 0, 180)
    corrected_reference_pose = aruco_correction*reference_pose

    corrected_reference_pose[2,3] = 400.0


    print("The corrected reference pose:", corrected_reference_pose)

    return corrected_reference_pose, aruco_correction


#%%
if __name__ == "__main__":
    given_marker_by_user = [0, 1, 2, 3]                     
    bin_locations = [
        [125, 200, 225],  # bin 1
        [250, 200, 225],  # bin 2
        [125, -75, 225],  # bin 3
        [250, -75, 225]   # bin 4
    ]
    mapping_list = identify_bin_locations("top_of_bins_new.png", given_marker_by_user, bin_locations)             #sorting function
    print("Mapping Dictionary:")
    print(mapping_list)

    marker_7_pose = poseEstimation("marker_7_pose.png", ID_no= 7)            #homogeneous matrix return
    print(marker_7_pose)

    Print_values = final_pose_estimation(marker_7_pose, mapping_list)              # pose estimation
