import minimalmodbus
from RobotiqGripper import *
import random

GRIPPER_PORT = 'COM5'

instrument = minimalmodbus.Instrument(GRIPPER_PORT, 9, debug=False)
instrument.serial.baudrate = 115200
gripper = RobotiqGripper(portname=GRIPPER_PORT, slaveaddress=9)

for i in range(10):
    pos = random.randint(0,255)
    gripper.goTo(position=pos,speed=255,force=255)