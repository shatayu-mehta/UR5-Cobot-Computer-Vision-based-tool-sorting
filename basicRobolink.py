from robodk import *
from robolink import *

RDK = Robolink()
robot = RDK.ItemUserPick('Select a robot', ITEM_TYPE_ROBOT)
if not robot.Valid():
    raise Exception('Load a valid RoboDK station first')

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
speed_linear = 100  # Set linear speed in mm/s
speed_joint = 100  # joint speed in deg/s
accel_linear = 100  # linear accel in mm/ss
accel_joints = 360  # joint accel in deg/ss
robot.setSpeed(speed_linear, speed_joint, accel_linear, accel_joints)  # Set linear and joint speed

home = [0, -90, 0, -90, 0, 0]
robot.MoveJ(home)
bin_reference = [23.122886, -82.230903, 57.897172, -65.666268, -90.000000, -66.877114]
robot.MoveJ(bin_reference)
robot.MoveJ(home)