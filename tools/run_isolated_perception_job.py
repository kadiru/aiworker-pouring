"""Bounded host launcher for 4070 fitting and optional isolated bottle physics.

Serializes this project's jobs and stops only its immutable child container
on competing GPU use, monitoring failure, or deadline. No automatic restart.
"""
import argparse
import datetime
import fcntl
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path('/home/kadir/aiworker-pouring-4070')
STUDY = ROOT/'learning/A-scale-dynamic-20261109-v1'
SIM = '0d4953102c0be267af64193e1d5afe5cf0847054f19a1bc8897097dee246dbf1'
GPU = 'GPU-cde23916-c5fa-f18e-a343-127f732cc2f6'
DEVICES = {'4070': GPU, '4090': 'GPU-ab1950b0-01dd-0fab-407f-2d17936b27f4'}
sys.path.append(str(ROOT))
from gpu_priority_guard import foreign_gpu_pids

def out(*args):
    return subprocess.check_output(args, text=True, timeout=20).strip()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu', choices=tuple(DEVICES), default='4070')
    p.add_argument('--helper', required=True)
    p.add_argument('--label', required=True)
    p.add_argument('--seconds', type=int, default=3600)
    p.add_argument('--minimum-free-gib', type=float, default=57)
    p.add_argument('--bottle-physics',action='store_true',help='Run the headless, kinematic bottle bench')
    p.add_argument('--shape-batch', help='Sealed robot batch inside shape-flow-v1')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    a=p.parse_args()
    device = DEVICES[a.gpu]
    assert Path(a.helper).name==a.helper and a.helper.endswith('.py')
    assert a.label.replace('-','').isalnum() and 0<a.seconds<=7200
    # The recording tree is mounted read-only in this launcher. Use the
    # caller's budget for it and check headroom on the writable study volume.
    assert a.minimum_free_gib>=0
    assert (STUDY/a.helper).is_file()
    if a.shape_batch:
        assert a.bottle_physics and a.helper == 'shape_robot_batch.py' and not a.arguments
        assert Path(a.shape_batch).name == a.shape_batch and a.shape_batch.endswith('.json')
        manifest = STUDY/'shape-flow-v1'/a.shape_batch
        assert manifest.is_file()
    elif a.bottle_physics:
        assert a.helper=='shape_flow_bench.py'
    with (STUDY/'isolated-job.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        subprocess.run([sys.executable,str(ROOT/'tools/verify_robot_training_storage.py'),
                        '--minimum-free-gib',str(a.minimum_free_gib)],check=True)
        if a.minimum_free_gib<10:
            assert shutil.disk_usage(STUDY).free>=2*1024**3
        sim=json.loads(out('docker','inspect',SIM))[0]
        assert sim['Id']==SIM and not sim['State']['Running']
        assert sim['Config']['Labels']['owner']=='aiworker-pouring'
        before=out('nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_memory','--format=csv,noheader')
        assert not any(r.split(',',1)[0].strip()==device for r in before.splitlines()),f'{a.gpu} occupied; refusing launch'
        dest=STUDY/a.label;dest.mkdir()
        args=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
        cmd=['docker','create','--name','aiworker_perception_'+a.gpu+'_'+a.label,'--label','owner=aiworker-pouring',
             '--label','purpose=perception-repair','--restart','no','--network','none',
             '--gpus','device='+device,'--cpuset-cpus','16-23','--cpus','4','--cpu-shares','256',
             '--memory','16g','--memory-swap','16g','--shm-size','1g','--pids-limit','512',
             '--user','1000:1000','--cap-drop','ALL','--security-opt','no-new-privileges',
             '-e','AIWORKER_GPU_UUID='+device,'-e','NVIDIA_VISIBLE_DEVICES='+device,'-e','NVIDIA_DRIVER_CAPABILITIES=compute,utility',
             '-e','OMP_NUM_THREADS=4','-e','MKL_NUM_THREADS=4','-e','OPENBLAS_NUM_THREADS=1',
             '-e','PYTHONDONTWRITEBYTECODE=1','-e','PYTHONPATH=/workspace/src:/workspace',
             '-v',str(ROOT)+':/workspace:ro','-v',str(STUDY)+':/workspace/learning/A-scale-dynamic-20261109-v1:rw',
             '-v','/home/kadir/isaac-sim:/isaac-sim:ro','--entrypoint','/usr/bin/nice',sim['Image'],
             '-n','10','/isaac-sim/python.sh','-u','/workspace/learning/A-scale-dynamic-20261109-v1/'+a.helper,*args]
        if a.bottle_physics:
            # Use the original project's simulator cache and Vulkan configuration,
            # under the same per-device lock and contention monitor as fitting.
            cmd[cmd.index('--user')+1]=sim['Config']['User'] or '0:0'
            cmd[cmd.index('purpose=perception-repair')]='purpose=bottle-physics'
            extra=[]
            for mount in sim['Mounts']:
                dst=mount['Destination']
                if dst in ('/root/.cache','/isaac-sim/kit/cache','/isaac-sim/kit/data'):
                    extra+=['-v',mount['Source']+':'+dst+(':rw' if mount['RW'] else ':ro')]
            env={k:v for k,v in (e.split('=',1) for e in sim['Config']['Env'])
                 if k in ('ACCEPT_EULA','VK_DRIVER_FILES','NVIDIA_DRIVER_CAPABILITIES','OMNICLIENT_HUB_EXE','MIN_DRIVER_VERSION')}
            cmd[cmd.index('NVIDIA_DRIVER_CAPABILITIES=compute,utility')]='NVIDIA_DRIVER_CAPABILITIES='+env.pop('NVIDIA_DRIVER_CAPABILITIES','compute,graphics,utility')
            for k,v in env.items(): extra+=['-e',k+'='+v]
            cmd[cmd.index('--entrypoint'):cmd.index('--entrypoint')]=extra+['--workdir','/isaac-sim']
            if a.shape_batch:
                output = ROOT/'outputs'/'shape-flow-v1'/a.label
                assert shutil.disk_usage(ROOT/'outputs').free > 4*1024**3
                output.mkdir(parents=True, exist_ok=False)
                output.chmod(0o2770)
                prefix = '/workspace/learning/A-scale-dynamic-20261109-v1'
                runtime = 'student-src' if a.shape_batch.startswith('evaluation-') else 'src'
                if a.shape_batch.startswith('dagger-'):runtime='dagger-src'
                if a.shape_batch.startswith('transport-v'):
                    revision = a.shape_batch.split('-')[1][1:]
                    assert revision.isdigit() and int(revision) >= 1
                    runtime = 'transport-src' if revision == '1' else 'transport-src-v'+revision
                if a.shape_batch.startswith('widegrip-'):runtime='widegrip-src'
                if a.shape_batch.startswith('widegrip-feedback-'):runtime='widegrip-feedback-src'
                if a.shape_batch.startswith('widegrip-portable-'):runtime='widegrip-eval-portable-src'
                if a.shape_batch.startswith(('widegrip-test-','widegrip-pilot-')):runtime='widegrip-eval-src'
                if a.shape_batch.startswith('curves-'):runtime='curves-src'
                if a.shape_batch.startswith(('curves-repair-','curves-direct-')):runtime='curves-repair-src'
                if a.shape_batch.startswith('curves-test-'):runtime='curves-student-src'
                if a.shape_batch.startswith('viewpair-'):runtime='viewpair-src'
                if a.shape_batch.startswith('viewpair-demo-'):runtime='viewpair-teach-src'
                if a.shape_batch.startswith('viewpair-fresh-'):runtime='viewpair-live-src'
                if a.shape_batch.startswith('outline-v'):
                    revision=a.shape_batch.split('-')[1][1:]
                    assert revision.isdigit()
                    runtime='outline-v'+revision+'-src'
                    if int(revision)>=6:
                        # Put the sealed runtime first on sys.path. Historical
                        # helper copies in the writable study directory can shadow it.
                        cmd[cmd.index(prefix+'/'+a.helper)]='/workspace/src/run_fountain.py'
                if a.shape_batch.startswith('feasibility-'):runtime='feasibility-src'
                more = ['--group-add','1000','-v',str(STUDY/'shape-flow-v1'/runtime)+':/workspace/src:ro',
                        '-v',str(output)+':/workspace/outputs/shape-flow-v1/'+a.label+':rw',
                        '-e','AIWORKER_AUTONOMY_BATCH='+prefix+'/shape-flow-v1/'+a.shape_batch,
                        '-e','AIWORKER_AUTONOMY_OUTPUT=/workspace/outputs/shape-flow-v1/'+a.label]
                cmd[cmd.index('PYTHONPATH=/workspace/src:/workspace')]='PYTHONPATH=/workspace/src:/workspace:'+prefix
                cmd[cmd.index('--entrypoint'):cmd.index('--entrypoint')]=more
            cmd+=['--allow-root']
        cid=out(*cmd);start=time.monotonic();reason=None;inspection_failures=0;snapshots=[]
        info=json.loads(out('docker','inspect',cid))[0]
        report=dict(container=cid,helper=a.helper,arguments=args,limits=info['HostConfig'],gpu_before=before,
                    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),simulator_started=a.bottle_physics)
        (dest/'before.json').write_text(json.dumps(report,indent=2)+'\n')
        try:
            out('docker','start',cid)
            while json.loads(out('docker','inspect',cid))[0]['State']['Running']:
                try:
                    rows=out('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader')
                    own={int(s.strip()) for s in out('docker','top',cid,'-eo','pid').splitlines()[1:]}
                    foreign=foreign_gpu_pids(rows,own,cid) if a.gpu=="4070" else foreign_gpu_pids(rows,own,cid,device)
                    if a.shape_batch and shutil.disk_usage(output).free < 3*1024**3:
                        reason='recording_volume_low_space';break
                    if foreign:reason=f'foreign_{a.gpu}_job';break
                    if time.monotonic()-start>a.seconds:reason='wall_deadline';break
                    if not snapshots or time.monotonic()-start-snapshots[-1]['elapsed']>=60:
                        snapshots.append(dict(elapsed=time.monotonic()-start,gpu_processes=rows))
                    inspection_failures=0
                except (subprocess.SubprocessError,OSError,ValueError,IndexError):
                    inspection_failures+=1
                    if inspection_failures>=3:reason='monitoring_failure';break
                time.sleep(2)
        finally:
            state=json.loads(out('docker','inspect',cid))[0]['State']
            if state['Running']:out('docker','stop','--timeout','5',cid)
            state=json.loads(out('docker','inspect',cid))[0]['State']
            log=subprocess.run(['docker','logs',cid],capture_output=True,text=True,timeout=20)
            (dest/'run.log').write_text(log.stdout+log.stderr)
            report.update(state=state,stop_reason=reason,elapsed=time.monotonic()-start,snapshots=snapshots,
                          gpu_after=out('nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader'))
            (dest/'completion.json').write_text(json.dumps(report,indent=2)+'\n')
        print(json.dumps(dict(container=cid,exit_code=state['ExitCode'],stop_reason=reason,elapsed=report['elapsed'])),flush=True)
        assert state['ExitCode']==0 and reason is None

if __name__=='__main__':main()
