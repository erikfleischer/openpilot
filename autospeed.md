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

# road nodes

 - samples are aggregated to nodes on the driven roads
 - a sample joins a node when it is within 8 m, heading differs by at most 30 deg, and altitude differs by at most 12 m
 - each node sits at the centroid of its samples
 - altitude separates road levels, with enough tolerance for GPS altitude differences between visits to the same road
 - filter out samples with low gps accuracy
 - filter out samples with invalid can
 - filter out samples where the car was not in drive
 - calculations on samples at a node:
    * number of samples
    * quantiles: 10 %, 50 %, 90 %
    * average
    * maximum
    * minimum
 - connections between nodes use a time based distance limit: 1.5 s * average speed + node radius

# integration into openpilot

 - goal: construct a vector of speed limits which fits into mpc cruise control
 - idea: construct vector of nodes ahead depending on current bearing and gps position
 - requirements:
   * speed limit based on curvature similar to the already curvature dependend speed limit
   * limit total acceleration similar to curvature speed limit
   * if more than three samples are available for a matching bearing:
     - put maximum recorded speed into the cruise control speed vector if it lower than the
       curvature dependend speed and the set cruise speed
   * if more than five samples are available:
     - put 90 % quantile of recorded speeds into the cruise control speed vector if it lower than the
       curvature dependend speed and the set cruise speed
- testing:
   * extend map to allow interactive calculation and display of the cruise control speed vector


# notes on UI

 - convert the confidence ball: red → no data, yellow → data on curvature, green → speed + curvature available
 - higher green values depending on the nummber of samples in the database


# thoughts

 - autospeed needs to depend on travel direction


# next steps

 - rebase on current master
 - bring back mpc based cruise control as in mpc-lead-trajectory-rebased
 - switch opendbc to fix-low-decel branch
 - create cruise speed limit output based on auto speed database which can be used as input to mpc based speed control
