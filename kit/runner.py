"""Staging-only G1/23 simulation. Never a physical controller or event scorer."""
import argparse, hashlib, json, math, pathlib, platform, re, xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter_ns
ROOT=pathlib.Path(__file__).resolve().parent
ASSETS=ROOT/'assets'/'unitree'
VERSION='pilot-checker-v8'
FEATURE_POLICY=dict(version='g1-dance-80-v2',status='Simulation rehearsal only. Official interface pending.',
    verified_source='https://github.com/awsdkk/Unitree_g1_23dof_Training_Template/tree/10254bffe3e2527da7f7669fbb5a6c2a97b1eb43/models/g1_23dof/Velocity',
    checkpoint_sha256='9f14dbac7a29cc62ac734d4831c82944c54e4454820622143ea612cbeb9c9210',
    selection='Velocity order. Stationary command and full-dance sine/cosine clock are rehearsal settings.',
    excluded_features=['ground_contact','terrain','noise_or_seed','root_pose','reference_motion','motion_token','future_frames','score'])
FEATURE_BLOCKS=tuple(dict(offset=i,size=n,field=f,unit=u,source=src,scale=1.) for i,n,f,u,src in (
    (0,3,'base_ang_vel','rad/s','pelvis gyro xyz'),(3,3,'projected_gravity','unit vector','down in pelvis frame'),
    (6,3,'command','m/s, m/s, rad/s','stationary twist'),(9,2,'phase','unitless','sine and cosine over the selected routine'),
    (11,23,'joint_pos','rad','encoder positions minus default_joint_pos'),(34,23,'joint_vel','rad/s','encoder velocities'),
    (57,23,'actions','unitless','previous raw actions, zeros at reset')))
JOINTS=['left_hip_pitch_joint', 'left_hip_roll_joint', 'left_hip_yaw_joint', 'left_knee_joint', 'left_ankle_pitch_joint', 'left_ankle_roll_joint', 'right_hip_pitch_joint', 'right_hip_roll_joint', 'right_hip_yaw_joint', 'right_knee_joint', 'right_ankle_pitch_joint', 'right_ankle_roll_joint', 'waist_yaw_joint', 'left_shoulder_pitch_joint', 'left_shoulder_roll_joint', 'left_shoulder_yaw_joint', 'left_elbow_joint', 'left_wrist_roll_joint', 'right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint', 'right_elbow_joint', 'right_wrist_roll_joint']
DEFAULT=[-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.35, 0.18, 0.0, 0.87, 0.0, 0.35, -0.18, 0.0, 0.87, 0.0]
SCALE=[0.548, 0.351, 0.548, 0.351, 0.439, 0.439, 0.548, 0.351, 0.548, 0.351, 0.439, 0.439, 0.548, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439, 0.439]
KP=[40.179, 99.098, 40.179, 99.098, 28.501, 28.501, 40.179, 99.098, 40.179, 99.098, 28.501, 28.501, 40.179, 14.251, 14.251, 14.251, 14.251, 14.251, 14.251, 14.251, 14.251, 14.251, 14.251]
KD=[2.558, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558, 6.309, 2.558, 6.309, 1.814, 1.814, 2.558, 0.907, 0.907, 0.907, 0.907, 0.907, 0.907, 0.907, 0.907, 0.907, 0.907]
FIELDS=frozenset(x['field'] for x in FEATURE_BLOCKS)
PERIODS={'R1':22.4,'R2':34.0}
POSES={'R1':[256,448,640],'R2':[332,680,1028]}
MOTIONS={'R1':'711c6c402ec529c351b0010e5ed4bc707e8b4b5076a673728c25b71b18a8d799','R2':'11260d0ccf94718ff73093fd8af482539d7fabf23b90052e80bd4fbebf6f7ab8'}
def verify_feature_contract(c):
    if (c.get('phase_period_s')!=PERIODS or c.get('feature_policy') != FEATURE_POLICY or c.get('evaluator_version')!=VERSION or
        c.get('observations')!=list(FEATURE_BLOCKS) or c.get('input')!={'name':'obs','shape':[1,80],'dtype':'float32'}):
        raise ValueError('Feature allowlist mismatch; evaluator refuses unverified observations')
    order=c.get('joint_order')
    if not isinstance(order,list) or len(order)!=23 or len(set(order))!=23 or order!=c.get('actuator_order') or order!=JOINTS:
        raise ValueError('Invalid order for the named encoder samples')
    if (c.get('version')!='g1-23-pilot-io-v7' or c.get('default_joint_pos')!=DEFAULT or c['output'].get('scale')!=SCALE
        or c.get('kp')!=KP or c.get('kd')!=KD or c.get('opset')!=18 or c.get('control_hz')!=40 or c.get('physics_hz')!=400):
        raise ValueError('Unexpected velocity interface or scaling')
    return c

WEIGHTS={'joint':45,'continuity':20,'tilt':15,'contact':10,'slip':10}
ALLOWED={'Identity','Constant','Add','Sub','Mul','Div','MatMul','Gemm','Tanh','Elu','Relu','Clip','Sigmoid','Concat','Reshape','Transpose','Slice','Gather','Unsqueeze','Squeeze','ReduceMean','Cast','Neg','Abs','Min','Max','Flatten'}
class Rejected(ValueError): pass
def read(p): return json.loads(pathlib.Path(p).read_text(encoding='utf8'))
def write(p,x): pathlib.Path(p).write_text(json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf8')
def sha(p):
    with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def npmod():
    import numpy as np
    return np
def deployment_format(sample):
    np=npmod()
    if set(sample)!=FIELDS:raise ValueError('Undeclared or missing policy field')
    parts=[]
    for spec in FEATURE_BLOCKS:
        values=np.asarray(sample[spec['field']],dtype=np.float32)
        if values.shape!=(spec['size'],) or not np.isfinite(values).all():raise ValueError('Invalid '+spec['field'])
        parts.append(values)
    return np.concatenate(parts).reshape(1,80)

def feature_builder(q,dq,gyro=(0,0,0),gravity=(0,0,-1),previous=None,tick=0,round_id='R1'):
    np=npmod()
    period=round(PERIODS[round_id]*40)
    angle=2*math.pi*(tick%period)/period
    return deployment_format(dict(base_ang_vel=gyro,projected_gravity=gravity,command=[0.]*3,
        phase=[math.sin(angle),math.cos(angle)],joint_pos=np.asarray(q)-DEFAULT,joint_vel=dq,
        actions=[0.]*23 if previous is None else previous))

def observation(data,qi,vi,rng,noise,previous,tick,round_id='R1'):
    np=npmod()
    w,x,y,z=data.qpos[3:7]
    down=[2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1]
    return feature_builder(data.qpos[qi]+rng.normal(0,noise,23),data.qvel[vi]+rng.normal(0,noise*4,23),
        data.qvel[3:6]+rng.normal(0,noise*4,3),np.asarray(down)+rng.normal(0,noise,3),previous,tick,round_id)

def targets(c,raw):
    np=npmod()
    lo,hi=np.asarray(c['output']['joint_limits']).T
    return np.clip(np.asarray(DEFAULT)+np.asarray(SCALE)*raw,lo,hi)

def create_contract(asset,output):
    tree=ET.parse(asset)
    order=[n.attrib['joint'] for n in tree.findall('actuator/motor')]
    limits={n.attrib['name']:[float(x) for x in n.attrib['range'].split()] for n in tree.findall('.//joint') if 'range' in n.attrib and 'name' in n.attrib}
    base=[]
    for name in order:
        base.append(-.18 if 'hip_pitch' in name or 'ankle_pitch' in name else .36 if 'knee' in name else .45 if 'elbow' in name else .14 if name.startswith('left_shoulder_roll') else -.14 if name.startswith('right_shoulder_roll') else 0.)
    assert order==JOINTS
    kp,kd=KP,KD
    write(output,{'version':'g1-23-pilot-io-v7','evaluator_version':VERSION,'feature_policy':FEATURE_POLICY,'status':'staging only','robot_profile':'unitree-g1-23-pilot','robot_sha256':sha(asset),'joint_order':order,'actuator_order':[n.attrib['name'] for n in tree.findall('actuator/motor')],
        'opset':18,'default_joint_pos':DEFAULT,'phase_period_s':PERIODS,'command':[0.,0.,0.], 'joint_armature':[v/(20*math.pi)**2 for v in KP],'ir_version_max':10,'batch_size':1,'max_policy_bytes':100_000_000,'default_environment_workers':3,
        'input':{'name':'obs','shape':[1,80],'dtype':'float32'},
        'observations':list(FEATURE_BLOCKS),
        'output':{'name':'actions','shape':[1,23],'dtype':'float32','mode':'raw actions, target = clip(default_joint_pos + scale * actions, joint_limits)','units':'unitless','scale':SCALE,'max_abs_raw':50.0,'joint_limits':[limits[n] for n in order]},
        'control_hz':40,'physics_hz':400,'kp':kp,'kd':kd,'reset':{'joint_rad':base,'base_xyz_m':[0,0,.79],'base_quaternion_wxyz':[1,0,0,0],'velocity':0},
        'example':{'joint_rad':base,'joint_rad_s':[0]*23,'actions':[(v-d)/a for v,d,a in zip(base,DEFAULT,SCALE)]}})
def make_ref(c,roundid):
    # A supplied robot trajectory is required. Never synthesize a substitute.
    ref=read(ROOT/f'reference-{roundid}.json')
    if ref['joint_order']!=c['joint_order'] or ref['round']!=roundid:raise ValueError('Reference mismatch')
    return ref
def verify_onnx_model(path,c):
    import onnx
    if path.stat().st_size>c['max_policy_bytes']: raise Rejected('policy_too_large')
    try: model=onnx.load(path,load_external_data=False)
    except Exception: raise Rejected('invalid_onnx') from None
    if list((x.domain,x.version) for x in model.opset_import)!=[('',c['opset'])] or not 1<=model.ir_version<=c['ir_version_max']: raise Rejected('unsupported_opset_or_ir')
    if model.functions or model.training_info or model.graph.sparse_initializer or len(model.graph.node)>256: raise Rejected('unsupported_graph')
    def tensor(t):
        if t.data_location!=onnx.TensorProto.DEFAULT or t.external_data: raise Rejected('external_weights')
        # A scalar still occupies storage and reported dimensions may not be negative.
        try: bytes_per_element=max(1,onnx.helper.tensor_dtype_to_np_dtype(t.data_type).itemsize)
        except (TypeError,ValueError,KeyError): raise Rejected('unsupported_graph') from None
        if any(d<0 for d in t.dims) or math.prod(t.dims)*bytes_per_element>c['max_policy_bytes']:
            raise Rejected('initializer_too_large')
    for t in model.graph.initializer: tensor(t)
    for node in model.graph.node:
        if node.domain or node.op_type not in ALLOWED: raise Rejected('unsupported_operator')
        for a in node.attribute:
            if a.type in (onnx.AttributeProto.GRAPH,onnx.AttributeProto.GRAPHS,onnx.AttributeProto.SPARSE_TENSOR,onnx.AttributeProto.SPARSE_TENSORS): raise Rejected('unsupported_graph')
            if a.HasField('t'): tensor(a.t)
            for t in a.tensors:tensor(t)
    for values,name in [(model.graph.input,'input'),(model.graph.output,'output')]:
        spec=c[name]
        if len(values)!=1: raise Rejected('wrong_tensor_count')
        item=values[0]; t=item.type.tensor_type
        dims=[d.dim_value if d.HasField('dim_value') else None for d in t.shape.dim]
        if item.name!=spec['name'] or dims!=spec['shape'] or t.elem_type!=onnx.TensorProto.FLOAT: raise Rejected('wrong_'+name+'_contract')
def preflight(path,c):
    import onnx,onnxruntime as ort
    np=npmod()
    verify_feature_contract(c)
    # The model is a fixed, read-only file for an E01 run. Drop the inspected Python
    # protobuf before the checker and ORT load it from disk rather than serializing it again.
    verify_onnx_model(path,c)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=1;opts.inter_op_num_threads=1
    opts.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    opts.log_severity_level=4
    try:
        onnx.checker.check_model(str(path))
        s=ort.InferenceSession(str(path),sess_options=opts,providers=['CPUExecutionProvider'])
    except Exception: raise Rejected('onnx_runtime_rejected') from None
    limits=np.asarray(c['output']['joint_limits'],dtype=np.float32)
    def infer(obs):
        try: y=s.run(['actions'],{'obs':obs})[0]
        except Exception: raise Rejected('inference_error') from None
        if y.shape!=(1,23) or not np.isfinite(y).all(): raise Rejected('nonfinite_or_invalid_output')
        if (np.abs(y[0])>c['output']['max_abs_raw']).any(): raise Rejected('action_bounds')
        return y[0]
    for delta in (0.,.01,-.01):
        infer(feature_builder(np.asarray(c['reset']['joint_rad'])+delta,[delta]*23))
    return infer
def export(c,path,fixture='valid'):
    import onnx
    from onnx import helper as h,TensorProto as T
    shape=[2 if fixture=='batch' else 1,46 if fixture=='dims' else 80]
    name='bad_obs' if fixture=='names' else 'obs'
    bias=list(c['reset']['joint_rad'])
    if fixture=='nonfinite': bias[0]=float('nan')
    if fixture=='bounds': bias[0]=80.
    if fixture=='fall':
        bias[0]=bias[6]=-1.6;bias[3]=bias[9]=2.30
    if fixture=='missed':
        bias[6]=-1.35;bias[9]=2.0
    bias=[(v-d)/a for v,d,a in zip(bias,DEFAULT,SCALE)]
    W=[0.]*(shape[1]*23)
    if fixture=='valid':
        for k in range(23):
            W[(11+k)*23+k]=-.03/SCALE[k]
            bias[k]*=1.03
    node=h.make_node('Gemm',[name,'weight','bias'],['actions'])
    graph=h.make_graph([node],'staging QA fixture',[h.make_tensor_value_info(name,T.FLOAT,shape)],[h.make_tensor_value_info('actions',T.FLOAT,[shape[0],23])],[h.make_tensor('weight',T.FLOAT,[shape[1],23],W),h.make_tensor('bias',T.FLOAT,[23],bias)])
    if fixture=='extra_input':graph.input.append(h.make_tensor_value_info('sim_ground_contact',T.FLOAT,[1,2]))
    model=h.make_model(graph,opset_imports=[h.make_opsetid('',16 if fixture=='opset' else c['opset'])],ir_version=10)
    onnx.save(model,path)
def scene(asset,sc):
    import mujoco as m
    np=npmod()
    xml=ET.parse(asset).getroot()
    # A single collision plane is required. The supplied MJCF already has one.
    for body in xml.findall('worldbody'):
        for geom in body.findall('geom'):
            if geom.get('type')=='plane':body.remove(geom)
    world=xml.find('worldbody')
    if xml.find('option') is None: ET.SubElement(xml,'option')
    xml.find('option').set('timestep','0.0025')
    ET.SubElement(world,'geom',{'name':'pilot_floor','type':'plane','size':'12 12 .1','priority':'1','friction':str(sc.get('friction',.9))+' .01 .001','rgba':'.24 .32 .4 1'})
    rng=np.random.default_rng(sc['terrain_seed'])
    rr=sc['roughness']
    if rr>0:
        for x in range(-3,4):
            for y in range(-3,4):
                h=float(rng.uniform(.12,1))*rr
                ET.SubElement(world,'geom',{'name':f'patch_{x}_{y}','type':'box','size':f'.033 .033 {h/2:.8f}','pos':f'{x*.07:.5f} {y*.07:.5f} {h/2:.8f}','priority':'1','friction':str(sc.get('friction',.9))+' .01 .001'})
    compiler=xml.find('compiler')
    folder=compiler.attrib.pop('meshdir','meshes')
    for mesh in xml.findall('.//mesh'):
        if 'file' in mesh.attrib: mesh.set('file',(asset.parent/folder/mesh.attrib['file']).resolve().as_posix())
    model=m.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
    # Same rehearsal motor inertia for CPU evaluation and GPU training.
    model.dof_armature[model.jnt_dofadr[model.actuator_trnid[:,0]]]=np.asarray(KP)/(20*math.pi)**2
    m.mj_setConst(model,m.MjData(model))
    return model
def compile_check(asset,c):
    import mujoco as m
    model=m.MjModel.from_xml_path(str(asset))
    names=[m.mj_id2name(model,m.mjtObj.mjOBJ_ACTUATOR,i) for i in range(model.nu)]
    joints=[m.mj_id2name(model,m.mjtObj.mjOBJ_JOINT,int(j)) for j in model.actuator_trnid[:,0]]
    if model.nu!=23 or names!=c['actuator_order'] or joints!=c['joint_order']: raise ValueError('Incorrect actuator mapping')
    return {'mujoco':m.__version__,'asset_sha256':sha(asset),'actuator_count':23,'actuators':names,'joints':joints}
def qscore(value,full,zero):
    return max(0.,min(1.,(zero-value)/(zero-full)))
def start_refs(ref):
    r=ref.get('round')
    if r not in PERIODS or ref.get('motion_sha256')!=MOTIONS[r]:
        raise ValueError('Wrong motion for this round')
    n=round(PERIODS[r]*40)
    if (ref['fps']!=40 or any(len(ref[k])!=n for k in ('joints','stance','base_up'))
        or [s['tick'] for s in ref['pose_starts']]!=POSES[r]
        or any(s['qpos'][7:]!=ref['joints'][s['tick']] for s in ref['pose_starts'])):
        raise ValueError('Invalid round timing or start pose')
    yield ref
    for pose in ref['pose_starts']:
        t=pose['tick']
        yield dict(ref,initial=pose,offset=t,**{key:ref[key][t:] for key in ('joints','stance','base_up')})
def rollup(rows):
    result={k:sum(r[k] for r in rows) for k in ['policy_inferences','physics_steps','completed_frames','total_frames']}
    result['metrics']={k:round(sum(r['metrics'][k] for r in rows)/len(rows),8) for k in WEIGHTS}
    result['technical']=round(sum(result['metrics'].values()),8)
    result['starts']=rows
    result['stop_reason']=next((r['stop_reason'] for r in rows if r['stop_reason']!='clip_complete'),'clip_complete')
    return result
def rollout(asset,c,ref,sc,infer,render=False):
    import mujoco as m
    np=npmod(); verify_feature_contract(c); model=scene(asset,sc); data=m.MjData(model)
    joints=model.actuator_trnid[:,0]; qi=model.jnt_qposadr[joints]; vi=model.jnt_dofadr[joints]
    if sc.get('mass',1.)!=1.:
        model.body_mass[1:]*=sc['mass'];model.body_inertia[1:]*=sc['mass']
        m.mj_setConst(model,data)
    data.qpos[:3]=c['reset']['base_xyz_m'];data.qpos[3:7]=c['reset']['base_quaternion_wxyz'];data.qpos[qi]=c['reset']['joint_rad']
    tick0=ref.get('offset',0)
    if tick0:
        data.qpos[:]=ref['initial']['qpos']
        data.qvel[:]=ref['initial']['qvel']
        data.qpos[2]+=sc['roughness']
    kp=np.asarray(c['kp'])*sc.get('gain',1.)
    kd=np.asarray(c['kd'])*sc.get('gain',1.)
    rand=np.random.default_rng(sc['domain_seed']+tick0)
    push_rng=np.random.default_rng(sc['domain_seed']+tick0+7165)
    baseid=int(model.jnt_bodyid[0])
    feet=[m.mj_name2id(model,m.mjtObj.mjOBJ_BODY,f'{s}_ankle_roll_link') for s in ['left','right']]
    if min(feet)<0: raise RuntimeError('Missing foot bodies')
    torso=m.mj_name2id(model,m.mjtObj.mjOBJ_BODY,'torso_link')
    if torso<0: raise RuntimeError('Missing torso')
    body_parent=model.body_parentid.tolist()
    m.mj_forward(model,data)
    score={k:0. for k in WEIGHTS}
    n=len(ref['joints']); stance_total=sum(sum(frame) for frame in ref['stance'])
    stop='clip_complete'; steps=0; inferences=0; frames=[]; raw=[]
    contact_force=np.zeros(6); foot_velocity=np.zeros(6)
    jac=np.zeros((3,model.nv))
    previous=np.zeros(23,dtype=np.float32)
    for k,target in enumerate(ref['joints']):
        if sc.get('push',0)>0 and k%100==10:
            a=push_rng.uniform(0,2*math.pi)
            data.qvel[:2]+=sc['push']*np.asarray([math.cos(a),math.sin(a)])
        obs=observation(data,qi,vi,rand,sc['noise_rad'],previous,tick0+k,ref["round"])
        previous=infer(obs)
        action=targets(c,previous); inferences+=1
        for _ in range(c['physics_hz']//c['control_hz']):
            data.ctrl[:]=kp*(action-data.qpos[qi])-kd*data.qvel[vi]
            m.mj_step(model,data);steps+=1
        if render: frames.append(data.xpos.copy())
        if not np.isfinite(data.qpos).all():stop='nonfinite_simulation';break
        up=float(data.xmat[torso,8])
        if data.qpos[2]<.42 or up<.45:stop='lost_balance';break
        forces=[0.,0.];points=[[],[]]
        for i in range(data.ncon):
            con=data.contact[i]
            bodies=[int(model.geom_bodyid[g]) for g in (con.geom1,con.geom2)]
            if 0 not in bodies:continue
            for f,b in enumerate(feet):
                if b in bodies:
                    m.mj_contactForce(model,data,i,contact_force)
                    if contact_force[0]>0.:
                        forces[f]+=float(contact_force[0])
                        m.mj_jac(model,data,jac,None,con.pos,b)
                        points[f].append(float(np.linalg.norm(jac[:2]@data.qvel)))
        actual=[v>5.0 for v in forces]
        slip=[sum(a)/len(a) if a else 0. for a in points]
        expected=ref['stance'][k]
        score['continuity']+=1
        score['joint']+=qscore(math.degrees(float(np.mean(np.abs(data.qpos[qi]-target)))),5.,25.)
        cos_angle=float(data.xmat[baseid,[2,5,8]]@ref['base_up'][k])
        score['tilt']+=qscore(math.degrees(math.acos(max(-1.,min(1.,cos_angle)))),5.,25.)
        score['contact']+=sum(a==b for a,b in zip(actual,expected))
        score['slip']+=sum(qscore(v*100.,3.,15.) for v,a,b in zip(slip,actual,expected) if a and b)
        raw.append({'frame':k,'actual_stance':actual,'expected_stance':expected,'normal_force_n':forces,'mean_contact_point_speed_m_s':slip})
    rounded=lambda x:round(float(x),8)
    report={k:rounded(v*WEIGHTS[k]/(2*n if k=='contact' else max(1,stance_total) if k=='slip' else n)) for k,v in score.items()}
    return {'metrics':report,'technical':rounded(sum(report.values())),'completed_frames':int(score['continuity']),'total_frames':n,
            'stop_reason':stop,'physics_steps':steps,'policy_inferences':inferences},frames,body_parent,raw
def replay_mp4(path,frames,parents,fps):
    import imageio_ffmpeg as ff
    np=npmod()
    w,h=480,360
    stream=ff.write_frames(str(path),(w,h),fps=fps,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',ffmpeg_log_level='error',output_params=['-movflags','+faststart','-map_metadata','-1'])
    stream.send(None)
    try:
        for frame in frames:
            canvas=np.full((h,w,3),[15,23,42],dtype='uint8')
            canvas[300:302,:,:]=[77,101,127]
            pts=np.column_stack((w/2+(frame[:,1]+.65*frame[:,0])*210,300-frame[:,2]*215))
            for i in range(2,len(pts)):
                j=parents[i]; a,b=pts[i],pts[j]
                if not np.isfinite([a,b]).all():continue
                xx,yy=np.linspace(a,b,25).astype(int).T
                for dx,dy in [(0,0),(1,0),(0,1),(-1,0),(0,-1),(2,0),(0,2)]:
                    canvas[np.clip(yy+dy,0,h-1),np.clip(xx+dx,0,w-1)]=[103,232,211]
            stream.send(canvas.tobytes())
    finally:stream.close()
def run_environments(asset,c,ref,scenarios,infer,requested_workers):
    if not scenarios or not 1<=requested_workers<=3:
        raise ValueError('Empty suite or unsupported environment worker count')
    workers=min(requested_workers,len(scenarios))
    def one(task):
        i,sc=task
        start=perf_counter_ns()
        rows=[];telemetry=[]
        for j,sub in enumerate(start_refs(ref)):
            item,visual,par,diag=rollout(asset,c,sub,sc,infer,render=i==0 and j==0)
            if j==0:frames,parents=visual,par
            rows.append(dict(item,start_tick=sub.get('offset',0)))
            telemetry.append(diag)
        r=rollup(rows)
        end=perf_counter_ns()
        return r,frames,parents,telemetry,(start,end)
    if workers==1:
        entries=[one(x) for x in enumerate(scenarios)]
    else:
        with ThreadPoolExecutor(max_workers=workers,thread_name_prefix='mujoco-env') as executor:
            # map retains manifest order. Each rollout has its own MjModel, MjData and RNG.
            entries=list(executor.map(one,enumerate(scenarios)))
    intervals=[x[4] for x in entries]
    overlap=any(a[0]<b[1] and b[0]<a[1] for i,a in enumerate(intervals) for b in intervals[i+1:])
    return entries,{'workers':workers,'scenario_count':len(entries),'overlap_observed':overlap,
        'rollout_wall_seconds':round((max(x[1] for x in intervals)-min(x[0] for x in intervals))/1e9,6)}
def run(args,c,asset):
    import mujoco,onnxruntime
    out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
    ref=read(args.reference)
    if args.suite is None:
        candidate=ROOT/f"practice-{ref['round']}.json"
        args.suite=candidate if candidate.is_file() else ROOT/'practice.json'
    suite=read(args.suite)
    if suite.get('round')!=ref['round']:
        raise ValueError('Test suite and reference belong to different rounds')
    if ref['joint_order']!=c['joint_order'] or ref['fps']!=c['control_hz'] or len(ref['joints'])!=len(ref['stance']):raise ValueError('Reference does not match pilot contract')
    policy=pathlib.Path(args.onnx)
    try:
        infer=preflight(policy,c)
        results=[]; private=[]
        entries,execution=run_environments(asset,c,ref,suite['scenarios'],infer,args.environment_workers or c['default_environment_workers'])
        for sc,(result,frames,parents,telemetry,_) in zip(suite['scenarios'],entries):
            results.append({'environment':sc['label'],**result})
            private.append({'environment':sc['label'],'telemetry':telemetry})
            if frames:replay_mp4(out/'replay.mp4',frames,parents,c['control_hz'])
    except Rejected as e:
        write(out/'rejected.json',{'reason':str(e)});return 3
    lineage={'evaluator':VERSION,'evaluator_sha256':sha(__file__),'interface':c['version'],'interface_sha256':sha(args.interface),'feature_policy':c['feature_policy']['version'],
        'robot_profile':c['robot_profile'],'robot_sha256':sha(asset),'reference_sha256':sha(args.reference),'policy_sha256':sha(policy),
        'source_sha256':args.source_sha,'mujoco':mujoco.__version__,'onnxruntime':onnxruntime.__version__,'provider':'CPUExecutionProvider','round':ref['round']}
    score={'staging':True,'reference_label':ref['label'],'lineage':lineage,'weights':WEIGHTS,'environments':results,
        'technical':round(sum(r['technical'] for r in results)/len(results),8),'aggregation':'trial_equal_starts_then_environments_v6'}
    write(out/'score.json',score)
    write(out/'private.json',{'lineage':lineage,'manifest_version':suite['version'],'manifest_sha256':sha(args.suite),'host':platform.node(),'execution':execution,'telemetry':private})
    (out/'evaluator.log').write_text('\n'.join([f'{VERSION} | MuJoCo {mujoco.__version__} | CPUExecutionProvider']+[f"{r['environment']}: {r['policy_inferences']} inferences, {r['physics_steps']} MuJoCo steps; {r['stop_reason']}" for r in results])+'\n',encoding='utf8')
    return 0
def main():
    global ASSETS
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['init','inspect','features','export','validate','run'])
    p.add_argument('--asset',type=pathlib.Path,default=ASSETS/'g1_23dof.xml')
    p.add_argument('--interface',type=pathlib.Path,default=ROOT/'interface.json')
    p.add_argument('--reference',type=pathlib.Path,default=ROOT/('reference-R1.json' if (ROOT/'reference-R1.json').exists() else 'reference-R2.json'))
    p.add_argument('--suite',type=pathlib.Path,default=None)
    p.add_argument('--out',default='run_check');p.add_argument('--onnx',default='policy.onnx')
    p.add_argument('--source-sha',default=None)
    p.add_argument('--environment-workers',type=int,choices=(1,2,3),help='Use 1 for serial or up to 3 concurrent environments (default: 3)')
    p.add_argument('--fixture',choices=['valid','names','dims','batch','opset','fall','missed','nonfinite','bounds','extra_input'],default='valid')
    p.add_argument('--feature-fixture',type=pathlib.Path,default=ROOT/'feature-fixture.json')
    a=p.parse_args()
    if a.mode=='init':
        create_contract(a.asset,a.interface)
        for r in [r for r in PERIODS if (ROOT/f'reference-{r}.json').exists()]:write(a.interface.parent/f'reference-{r}.json',make_ref(read(a.interface),r))
        values=read(a.interface)
        q=[round((i-11)*.01,4) for i in range(23)]
        dq=[round((11-i)*.04,4) for i in range(23)]
        packet=dict(base_ang_vel=[.1,-.2,.3],projected_gravity=[0.,0.,-1.],command=[0.,0.,0.],phase=[0.,1.],
                    joint_pos=q,joint_vel=dq,actions=[round(i*.03,4) for i in range(23)])
        write(a.feature_fixture,{'version':FEATURE_POLICY['version'],'joint_order':values['joint_order'],'valid_sensor_packet':packet,
            'expected_tensor':[sum(packet.values(),[])],'reject_fields':FEATURE_POLICY['excluded_features']})
        return
    c=verify_feature_contract(read(a.interface))
    if a.mode=='features':
        test=read(a.feature_fixture)
        assert test['version']==FEATURE_POLICY['version'] and test['joint_order']==c['joint_order']
        p=test['valid_sensor_packet']; x=deployment_format(p); np=npmod()
        np.testing.assert_array_equal(x,np.asarray(test['expected_tensor'],dtype=np.float32))
        for k in test['reject_fields']:
            try:deployment_format({**p,k:0})
            except ValueError:continue
            raise AssertionError('Undeclared feature accepted: '+k)
        print(json.dumps({'feature_policy':test['version'],'allowed_fields':[o['field'] for o in FEATURE_BLOCKS],
            'tensor_shape':x.shape,'dtype':str(x.dtype),'forbidden_field_fixtures_rejected':len(test['reject_fields']),'status':'PASS'}))
        return
    if a.mode=='inspect': print(json.dumps(compile_check(a.asset,c),indent=2));return
    if a.mode=='export': export(c,pathlib.Path(a.onnx),a.fixture);print(sha(a.onnx));return
    if a.mode=='validate':
        try: preflight(pathlib.Path(a.onnx),c)
        except Rejected as e:print(str(e));return 3
        print('validated CPUExecutionProvider');return
    return run(a,c,a.asset)
if __name__=='__main__':raise SystemExit(main())