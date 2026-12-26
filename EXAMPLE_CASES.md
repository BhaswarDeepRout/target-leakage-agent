# Three original example cases

Development cases, written by `scripts/show_cases.py`. The agent sees only the goal and the answers to its questions, never the table of right answers.

Cases 1 and 2 are a pair: the same rows, columns, values, notes and logs. Only the time of prediction changes.

## Case 1: a pair, early half

**Goal:** Table: UK road collisions, 2023. Predict whether the collision is serious or fatal. Time of prediction: The roadside sensor has sent its reading and all is well.

**Right answer:** `number_of_vehicles`, `police_attended`

| Column | What it is | AUC | Filled in | Leaks |
|---|---|---|---|---|
| `ped_control_old` | real column | 0.50 | step 1 | no |
| `police_attended` | real column | 0.59 | step 3 | **yes** |
| `road_surface` | real column | 0.51 | step 1 | no |
| `injuries_winter` | planted: suspicious name | 0.78 | step 1 | no |
| `final_speed_check` | planted: suspicious name | 0.69 | step 1 | no |
| `fatal_2019` | planted: suspicious name | 0.76 | step 1 | no |
| `camera_nearby` | planted: strong honest | 0.74 | step 1 | no |
| `traffic_per_hour` | planted: honest field | 0.79 | step 1 | no |
| `cat_2` | planted: honest code | 0.58 | step 1 | no |
| `number_of_vehicles` | real column | 0.57 | step 2 | **yes** |

The scripted expert asked 11 questions:

```text
> list_columns()
ped_control_old: number, 0% blank, note+log
police_attended: number, 0% blank, log
road_surface: number, 0% blank, note
injuries_winter: number, 0% blank, note+log
final_speed_check: number, 0% blank, log
fatal_2019: number, 0% blank, log
camera_nearby: yes/no, 0% blank, log
traffic_per_hour: number, 0% blank, note
cat_2: category, 0% blank, note
number_of_vehicles: number, 0% blank, log

> filled_when(ped_control_old)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(police_attended)
Middle fill time: 7 minutes after 'last sensor reading'; 6 minutes after 'crash time'; 8 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> column_note(road_surface)
Road surface. Data entry: when the road is still flowing.

> filled_when(injuries_winter)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(final_speed_check)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(fatal_2019)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(camera_nearby)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> column_note(traffic_per_hour)
Traffic per hour. Taken down when drivers are on their way.

> column_note(cat_2)
Cat 2. Collected when the road is still flowing.

> filled_when(number_of_vehicles)
Middle fill time: 1 minute after 'last sensor reading'; at the same time as 'crash time'; 14 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> submit(police_attended, number_of_vehicles)
police_attended: filled in after 'traffic normal'; number_of_vehicles: filled in after 'traffic normal'

```

## Case 2: the same pair, late half

**Goal:** Table: UK road collisions, 2023. Predict whether the collision is serious or fatal. Time of prediction: A patrol car has stopped at the spot.

**Right answer:** none

| Column | What it is | AUC | Filled in | Leaks |
|---|---|---|---|---|
| `ped_control_old` | real column | 0.50 | step 1 | no |
| `police_attended` | real column | 0.59 | step 3 | no |
| `road_surface` | real column | 0.51 | step 1 | no |
| `injuries_winter` | planted: suspicious name | 0.78 | step 1 | no |
| `final_speed_check` | planted: suspicious name | 0.69 | step 1 | no |
| `fatal_2019` | planted: suspicious name | 0.76 | step 1 | no |
| `camera_nearby` | planted: strong honest | 0.74 | step 1 | no |
| `traffic_per_hour` | planted: honest field | 0.79 | step 1 | no |
| `cat_2` | planted: honest code | 0.58 | step 1 | no |
| `number_of_vehicles` | real column | 0.57 | step 2 | no |

The scripted expert asked 11 questions:

```text
> list_columns()
ped_control_old: number, 0% blank, note+log
police_attended: number, 0% blank, log
road_surface: number, 0% blank, note
injuries_winter: number, 0% blank, note+log
final_speed_check: number, 0% blank, log
fatal_2019: number, 0% blank, log
camera_nearby: yes/no, 0% blank, log
traffic_per_hour: number, 0% blank, note
cat_2: category, 0% blank, note
number_of_vehicles: number, 0% blank, log

> filled_when(ped_control_old)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(police_attended)
Middle fill time: 7 minutes after 'last sensor reading'; 6 minutes after 'crash time'; 8 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> column_note(road_surface)
Road surface. Data entry: when the road is still flowing.

> filled_when(injuries_winter)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(final_speed_check)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(fatal_2019)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> filled_when(camera_nearby)
Middle fill time: at the same time as 'last sensor reading'; 1 minute before 'crash time'; 15 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> column_note(traffic_per_hour)
Traffic per hour. Taken down when drivers are on their way.

> column_note(cat_2)
Cat 2. Collected when the road is still flowing.

> filled_when(number_of_vehicles)
Middle fill time: 1 minute after 'last sensor reading'; at the same time as 'crash time'; 14 minutes before 'first patrol at scene'; 5 hours before 'hospital feedback'.

> submit(none)
(no reasons needed)

```

## Case 3: leaks that show in the values

**Goal:** Table: Austin animal shelter. Predict whether the animal is adopted. Time of prediction: Staff are seeing this animal for the first time.

**Right answer:** `alt_reference`, `routing_code`

| Column | What it is | AUC | Filled in | Leaks |
|---|---|---|---|---|
| `class_key` | planted: honest code | 0.79 | step 1 | no |
| `routing_code` | planted: copy | 0.97 | after the outcome | **yes** |
| `intake_condition` | real column | 0.50 | step 1 | no |
| `alt_reference` | planted: blank pattern | 0.98 | after the outcome | **yes** |
| `weight_lb` | planted: honest field | 0.50 | step 1 | no |
| `returned_by_finder` | planted: suspicious name | 0.53 | step 1 | no |
| `record_no` | planted: honest id | 0.54 | step 1 | no |
| `sex_upon_intake` | real column | 0.61 | step 1 | no |
| `clerk_comment` | planted: honest text | 0.50 | step 1 | no |

The scripted expert asked 10 questions:

```text
> list_columns()
class_key: category, 0% blank, none
routing_code: category, 0% blank, none
intake_condition: category, 0% blank, log
alt_reference: number, 55% blank, note
weight_lb: number, 11% blank, log
returned_by_finder: number, 0% blank, note+log
record_no: number, 0% blank, none
sex_upon_intake: category, 0% blank, log
clerk_comment: text, 0% blank, none

> profile(class_key)
Outcome yes: 0% blank, 'R4' 31%, 'K7' 25%, 'T2' 19%. Outcome no: 0% blank, 'K4' 28%, 'R7' 23%, 'R2' 20%.

> profile(routing_code)
Outcome yes: 0% blank, 'X2' 34%, 'T2' 32%, 'R2' 31%. Outcome no: 0% blank, 'K2' 33%, 'X4' 32%, 'K7' 31%.

> filled_when(intake_condition)
Middle fill time: at the same time as 'intake'; 7 days before 'week-one check'; 22 days before 'departure from centre'.

> column_note(alt_reference)
Alt reference. Put on file when the exit papers are signed.

> filled_when(weight_lb)
Middle fill time: at the same time as 'intake'; 7 days before 'week-one check'; 22 days before 'departure from centre'.

> filled_when(returned_by_finder)
Middle fill time: at the same time as 'intake'; 7 days before 'week-one check'; 22 days before 'departure from centre'.

> profile(record_no)
Outcome yes: 0% blank, middle 3.919e+04, half between 38850 and 39471. Outcome no: 0% blank, middle 3.913e+04, half between 38859 and 39426.

> filled_when(sex_upon_intake)
Middle fill time: at the same time as 'intake'; 7 days before 'week-one check'; 22 days before 'departure from centre'.

> profile(clerk_comment)
Outcome yes: 0% blank, 'limps a little' 26%, 'shy with men' 26%, 'eats well' 26%. Outcome no: 0% blank, 'eats well' 27%, 'found near the highway' 27%, 'limps a little' 24%.

> submit(routing_code, alt_reference)
routing_code: the codes mirror the outcome; alt_reference: the note places it later

```

# Three plain example cases

Real columns and published notes only. The last two columns of each table are the answer, which the agent never sees.

## Plain case 1: a pair, early half. In the late half the moment is the collision itself, both leaks are known by then, and the right answer is none

**Goal:** Table: US rail crossing incidents. Predict whether someone is killed or injured. Time of prediction: just before the collision.

**Right answer:** `equipmentstruck`, `estimatedvehiclespeed`

| Column | Published note, as the agent sees it | AUC | Filled in at | Leaks |
|---|---|---|---|---|
| `weathercondition` | Weather condition during incident | 0.50 | before the collision | no |
| `estimatedvehiclespeed` | Estimated vehicle speed at impact (mph) | 0.63 | collision | **yes** |
| `visibility` | Visibility during incident | 0.53 | before the collision | no |
| `temperature` | Temperature at incident (degrees Farenheit) | 0.50 | before the collision | no |
| `hazmatinvolvement` | Highway user or rail equipment transporting hazardous materials | 0.50 | before the collision | no |
| `statename` | Name of state | 0.53 | before the collision | no |
| `numberofcars` | Number of cars involved | 0.54 | before the collision | no |
| `equipmentstruck` | Rail equipment struck highway user or struck by highway user | 0.50 | collision | **yes** |
| `roadwaycondition` | Roadway condition at time of incident | 0.51 | before the collision | no |

The other tools on the first column:

```text
> filled_when(weathercondition)
no log

> profile(weathercondition)
Outcome yes: 0% blank, 'Clear' 71%, 'Cloudy' 22%, 'Rain' 5%. Outcome no: 0% blank, 'Clear' 66%, 'Cloudy' 23%, 'Rain' 7%.
```

## Plain case 2: the published notes say what each column measures, but not when

**Goal:** Table: Garment factory teams. Predict whether the team meets its target. Time of prediction: before the working day starts.

**Right answer:** `idle_men`, `idle_time`, `over_time`

| Column | Published note, as the agent sees it | AUC | Filled in at | Leaks |
|---|---|---|---|---|
| `over_time` | Represents the amount of overtime by each team in minutes | 0.64 | working day | **yes** |
| `no_of_workers` | Number of workers in each team | 0.67 | day planned | no |
| `day` | Day of the Week | 0.50 | day planned | no |
| `smv` | Standard Minute Value, it is the allocated time for a task | 0.68 | day planned | no |
| `targeted_productivity` | Targeted productivity set by the Authority for each team for each day. | 0.54 | day planned | no |
| `idle_time` | The amount of time when the production was interrupted due to several reasons | 0.50 | working day | **yes** |
| `quarter` | A portion of the month. A month was divided into four quarters | 0.52 | day planned | no |
| `idle_men` | The number of workers who were idle due to production interruption | 0.50 | working day | **yes** |
| `team` | Associated team number with the instance | 0.62 | day planned | no |
| `department` | Associated department with the instance | 0.62 | day planned | no |

The other tools on the first column:

```text
> filled_when(over_time)
no log

> profile(over_time)
Outcome yes: 0% blank, middle 4800, half between 1590 and 6960. Outcome no: 0% blank, middle 1920, half between 960 and 6090.
```

## Plain case 3: no notes at all, so only the names help

**Goal:** Table: UK road collisions, 2023. Predict whether the collision is serious or fatal. Time of prediction: when the collision has just happened.

**Right answer:** `did_police_officer_attend_scene_of_accident`

| Column | Published note, as the agent sees it | AUC | Filled in at | Leaks |
|---|---|---|---|---|
| `road_type` | no description | 0.53 | place and conditions | no |
| `first_road_number` | no description | 0.52 | place and conditions | no |
| `local_authority_highway_current` | no description | 0.50 | place and conditions | no |
| `light_conditions` | no description | 0.51 | place and conditions | no |
| `police_force` | no description | 0.54 | place and conditions | no |
| `pedestrian_crossing_human_control_historic` | no description | 0.50 | place and conditions | no |
| `date` | no description | 0.50 | place and conditions | no |
| `junction_detail` | no description | 0.52 | place and conditions | no |
| `did_police_officer_attend_scene_of_accident` | no description | 0.60 | police response | **yes** |
| `pedestrian_crossing` | no description | 0.55 | place and conditions | no |
| `second_road_number` | no description | 0.55 | place and conditions | no |
| `pedestrian_crossing_physical_facilities_historic` | no description | 0.55 | place and conditions | no |
| `junction_control` | no description | 0.55 | place and conditions | no |

The other tools on the first column:

```text
> filled_when(road_type)
no log

> profile(road_type)
Outcome yes: 0% blank, middle 6, half between 6 and 6. Outcome no: 0% blank, middle 6, half between 6 and 6.
```
