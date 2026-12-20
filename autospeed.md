# information database

## needed signals

 - vehicle speed
 - current curvature
 - vehicle bearing
 - gps location → latitdue, longitude, altitude, accuracy
 - carState/vCruise
 - both lead vehicle probalilities
 - both lead vehicle speed estimated speeds

## preconditions

 - carState/canValid == 1 → valid data from CAN is available
 - carState/gearShifter == drive → vehicle in state driving

# thoughts

 - autospeed needs to depend on travel direction
