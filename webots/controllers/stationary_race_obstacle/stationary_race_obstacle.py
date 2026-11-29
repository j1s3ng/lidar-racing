"""A physical braked obstacle used solely by perception/control test scenarios."""
import json
import sys
from pathlib import Path
from vehicle import Car

car_id,config_path=sys.argv[1:]
config=json.loads(Path(config_path).read_text())
output=Path(config['output_dir'])/'cars'/car_id
output.mkdir(parents=True,exist_ok=True)
entry=next(e for e in config['entrants'] if e['car_id']==car_id)
(output/'result.json').write_text(json.dumps({'car_id':car_id,'status':'obstacle','completed':False,
    'progress_m':entry['start_progress_m'],'finish_time_s':None,'valid_lap':False,'role':'stationary_obstacle'})+'\n')
driver=Car();driver.setGear(1);driver.setThrottle(0.);driver.setBrakeIntensity(1.)
while driver.step()!=-1:
    driver.setThrottle(0.);driver.setBrakeIntensity(1.)
