# Shatayu Mehta and Lincoln Meister contributed to this script

import tensorflow as tf
import keras as keras
import numpy as np
import cv2
from cv2 import aruco as aruco
import time
import minimalmodbus
import numpy as np

from RobotiqGripper import*
from robolink import *
from robodk import *
import Hw2_a_driver as hw2_a

CAMERA_FOCUS = 420.0
CAMERA_INDEX = 0
RESOLUTION = (640,480)

# ARUCO PARAMETERS
MARKER_LENGTH = 50.0 # [mm]
CAMERA_MATRIX_FILE = f'cameraMatrix_RobotiqWristCam_640x480.npy'
DISTORTION_COEFF_FILE = f'distCoeffs_RobotiqWristCam_640x480.npy'
cameraMatrix = np.load(CAMERA_MATRIX_FILE)
distCoeffs = np.load(DISTORTION_COEFF_FILE)
aruco_dict = aruco_dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50)  # Choose an ArUco dictionary ID
parameters = cv2.aruco.DetectorParameters()
font = cv2.FONT_HERSHEY_SIMPLEX  # font for displaying text


# ROBOT PARAMETERS:
RUN_ON_ROBOT = False # change this to true when running this in lab

# GRIPPER PARAMETERS:
GRIPPER_PORT = 'COM8' # confirm this port before running [COM5 for Robot1, COM16 for Robot3]

# FULL PATH TO WHERE YOUR TRAINED MODEL IS STORED
MODEL_PATH = 'lab5model_apr15.keras'

# edit this if your class labels are a different order
# or if you load them using your Cataloger functions
classes = {0: 'Hammer', 1: 'Pliers', 2: 'Screwdriver', 3: 'Wrench'}

## Initialize RoboDK
RDK = Robolink() 
robot = RDK.ItemUserPick('Select a robot', ITEM_TYPE_ROBOT)
if not robot.Valid():
    raise Exception('No robot selected or available')

if RUN_ON_ROBOT: 
    # if running on robot, connect to the robot

    success = robot.Connect()
    status, status_msg = robot.ConnectedState()
    if status != ROBOTCOM_READY:
        print(status_msg)
        raise Exception("Failed to connect: " + status_msg)
    RDK.setRunMode(RUNMODE_RUN_ROBOT)

# set robot parameters
joints_ref = robot.Joints()
target_ref = robot.Pose()
pos_ref = target_ref.Pos()
robot.setPoseFrame(robot.PoseFrame())
robot.setPoseTool(robot.PoseTool())
speed_linear = 150                          # Set linear speed in mm/s
speed_joint = 150                          # joint speed in deg/s
accel_linear = 150                         # linear accel in mm/ss
accel_joints= 150                           # joint accel in deg/ss
robot.setSpeed(speed_linear,speed_joint,accel_linear,accel_joints)    # Set linear and joint speed 

# gripper doesn't work on rdk simulation, so no need to call it when simulating
if RUN_ON_ROBOT: 
    # ## Initialize Gripper
    instrument = minimalmodbus.Instrument(GRIPPER_PORT, 9, debug = False) ##############################################
    instrument.serial.baudrate = 115200
    gripper = RobotiqGripper(portname=GRIPPER_PORT,slaveaddress=9)


if RUN_ON_ROBOT:
    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        print("Cannot open camera {}".format(CAMERA_INDEX))
        exit()

    # Turn off Autofocus
    cam.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    # set camera parameters
    cam.set(cv2.CAP_PROP_FRAME_WIDTH, RESOLUTION[0])
    cam.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
    cam.set(cv2.CAP_PROP_FOCUS, CAMERA_FOCUS)

#%%


def storeM(model):
    given_model = tf.keras.models.load_model('sample_model.keras')

    return model
pass

def camera_multiple_frames_capture(cam, num_frames, junk_folder, last_frame_name):

    for _ in range(5):
        cam.read()

    # 2) Capture frames
    num_frames = 10
    frames = []
    for i in range(num_frames):
        ret, frame = cam.read()           # grab a frame
        if not ret:
            print(f"Frame {i} grab failed, stopping.")
            break
        frames.append(frame)              # store it
        cv2.imshow("Live Capture", frame)
        if cv2.waitKey(50) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

    ##Create 'junk' folder if it doesn't exist
    junk_folder = "junk"
    if not os.path.exists(junk_folder):
        os.makedirs(junk_folder)

    if frames:  # Check if frames list is not empty
        # Save the last frame separately
        last_frame = frames[-1]
        cv2.imwrite(last_frame_name, last_frame)
        
        # Save all other frames to junk folder
        for idx, img in enumerate(frames[:-1]):  # Exclude the last frame
            cv2.imwrite(os.path.join(junk_folder, f"capture_{idx:02d}.png"), img)
    else:
        print("No frames captured.")
    return frames


def capture_and_sort_tool(image_path,pick_pose, pick_clear_pose, index):

    # 2) Capture image
    
    
    frame = cv2.imread(image_path)
    class_names = ['Hammer', 'Pliers', 'Screwdriver', 'Wrench']

    stored_model_path = "Mehta_shatayu_trained_model_04_22_03_20.keras" ######GIVE YOUR MODEL PATH HERE#######
    model = keras.models.load_model(stored_model_path)
    
    # 3) Preprocess & classify
    img_rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (320, 240))
    input_tensor= tf.expand_dims(img_resized, axis=0)
    probs       = model(input_tensor).numpy()[0]
    pred_idx    = np.argmax(probs)
    tool_name   = class_names[pred_idx]
    print(f"Detected tool = {tool_name}, confidence = {probs[pred_idx]:.2f}")

    # 4) Move to the corresponding bin

    bin_id = next(bid for bid, name in bin_tool_map.items() if name == tool_name)
    bin_pose = tool_bin_poses[tool_name]
    print(f"Moving to bin {bin_id} for '{tool_name}': {bin_pose}")
    
    robot.MoveL(pick_clear_pose)
    robot.MoveL(pick_pose)
    if RUN_ON_ROBOT:
        gripper.closeGripper(175, 150)
    robot.MoveL(pick_clear_pose)
    robot.MoveL(above_bins_picture)
    robot.MoveL(bin_pose)
    if RUN_ON_ROBOT:   
        gripper.openGripper(255, 255)
    robot.MoveL(above_bins_picture)

#%%
if RUN_ON_ROBOT:                  
    gripper.activate()
    

original_tool_pose = transl(0,0,190)                        # TCP at gripper fingertips closed (from robot flange)
flange_to_camera = transl(0,43.75,10)*rotx(np.deg2rad(-30)) # camera frame w.r.t flange frame
tcp_to_camera = invH(original_tool_pose)*flange_to_camera   # camera frame w.r.t gripper frame
camera_to_tcp = invH(flange_to_camera)*original_tool_pose   # gripper fingertips w.r.t camera frame

# home = RDK.Item('home').Pose()
home= [0.000000, -90.000000, 0.000000, -90.000000, 0.000000, 0.000000]

# -- tool locations
tool_0 = RDK.Item('tool 0').Pose() # if you use the provided RDK Station
tool_relative_x_coordinates = [0, -225, -450, -640] # w.r.t tool 0
tool_1 = RDK.Item('tool 1').Pose()
tool_2 = RDK.Item('tool 2').Pose()
tool_3 = RDK.Item('tool 3').Pose()
tool_4 = RDK.Item('tool 4').Pose()

tool_2_ref = RDK.Item('tool2_ref').Pose()
tool_3_ref = RDK.Item('tool3_ref').Pose()
tool_4_ref = RDK.Item('tool4_ref').Pose()

tool_intermediate_poses = [tool_0, tool_2_ref, tool_3_ref, tool_4_ref]

tool_pics = []
for pose in tool_intermediate_poses:
    transformed = pose * camera_to_tcp
    tool_pics.append(transformed)

# #move over tool 1 and get its picture
robot.MoveJ(home)
robot.MoveJ(tool_0)


bin_reference = RDK.Item('bin reference').Pose()
marker_7_picture = bin_reference * camera_to_tcp

#move to ref and get the picture
robot.MoveL(bin_reference)
robot.MoveL(marker_7_picture)

if RUN_ON_ROBOT:
    last_frame = camera_multiple_frames_capture(cam, 10, 'marker_7_pose_junk', 'marker_7_pose.png')



#get picture

given_marker_by_user = [0, 1, 2, 3]
bin_relative_translations = [   
                                [250, -75, 225],
                                [125, -75, 225],
                                [125, 200, 225],
                                [250, 200, 225]
                            ] 




above_bins_offset = [200, 0, -100] # translation offset w.r.t corrected bin reference
marker_7_pose = hw2_a.poseEstimation('marker_7_pose.png', ID_no= 7)
corrected_bin_reference, aruco_correction = hw2_a.final_pose_estimation_without_bins(marker_7_pose)


above_bins_pose = corrected_bin_reference*transl(*above_bins_offset)
above_bins_picture = above_bins_pose* camera_to_tcp
# robot.MoveL(above_bins_pose)
robot.MoveL(above_bins_picture)

#move above the bins and get the image
if RUN_ON_ROBOT:
    last_frame_2 = camera_multiple_frames_capture(cam, 10, 'Junk_bins', 'top_of_bins_new.png')

sorted_bins = hw2_a.identify_bin_locations( 'top_of_bins_new.png', given_marker_by_user, bin_relative_translations)
####OR######
print('THE SORTED BINS ARE AS:', sorted_bins)
#%%
# 1) Map each bin ID to its tool name
bin_tool_map = {bin_id: classes[bin_id] for bin_id in sorted_bins.keys()}
print("mapped dict:", bin_tool_map)

# 2) Build both:
#    a) a dict tool_name → its world‐frame bin pose
#    b) a list of bin poses in the same order as your sorted_bins keys
tool_bin_poses = {}
bin_pose_list    = []

for bin_id, translation in sorted_bins.items():
    tool_name = bin_tool_map[bin_id]            # e.g. 0 → 'Hammer'
    offset    = transl(*translation)            # build the translation Mat
    pose      = corrected_bin_reference * offset  # full world‐frame pose
    
    tool_bin_poses[tool_name] = pose            # store in dict
    bin_pose_list.append(pose)                  # append to list
print('dict;', tool_bin_poses)


#%%


#main tool pickup code starts here


robot.MoveJ(tool_0)
robot.MoveL(tool_pics[0])
if RUN_ON_ROBOT:   
    gripper.openGripper(255, 255)
if RUN_ON_ROBOT:
    tool1_image = camera_multiple_frames_capture(cam, 10, 'Tool_images','tool_1_final.png')
else:
    tool1_image = 'tool_1.png'
capture_and_sort_tool('tool_1_final.png', tool_1, tool_0, 1)
#move over tool 2 and get its picture
robot.MoveL(tool_pics[1])
if RUN_ON_ROBOT:
    tool2_image= camera_multiple_frames_capture(cam, 10,'Tool_images','tool_2_final.png')
else:
    tool2_image = 'tool_2.png'
capture_and_sort_tool('tool_2_final.png', tool_2, tool_2_ref, 2)
#move over tool 3 and get its picture
robot.MoveL(tool_pics[2])
if RUN_ON_ROBOT:
    tool3_image= camera_multiple_frames_capture(cam, 10,'Tool_images','tool_3_final.png')
else:
    tool3_image = 'tool_3.png'
capture_and_sort_tool('tool_3_final.png', tool_3, tool_3_ref, 3)
#move over tool 4 and get its picture
robot.MoveL(tool_pics[3])
if RUN_ON_ROBOT:
    tool4_image= camera_multiple_frames_capture(cam, 10,'Tool_images','tool_4_final.png')
else:
    tool4_image = 'tool_4.png'
capture_and_sort_tool('tool_4_final.png', tool_4, tool_4_ref, 4)
robot.MoveL(tool_0)
robot.MoveJ(home)

# robot.MoveL(tool_1)
# if RUN_ON_ROBOT:
#     gripper.closeGripper(175, 150)
# robot.MoveL(tool_0)
# robot.MoveL(above_bins_picture)
# robot.MoveL(bin_pose_list[0])
# if RUN_ON_ROBOT:   
#     gripper.openGripper(255, 255)


