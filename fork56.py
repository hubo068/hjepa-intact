"""Restore a full batch to the same indices, with a no-step kinematic refresh.
PhysX contact warm starts are not exported. Repeated branches quantify that limitation.
"""
import torch,numpy as np
def as_tensor(x):
    return x if torch.is_tensor(x) else x.torch
def exported(core):
    sc=core.scene
    st=dict(articulation={},rigid_object={},deformable_object={},gripper={})
    for k,parts in (('articulation',sc.articulations),('rigid_object',sc.rigid_objects)):
        for name,obj in parts.items():
            d=obj.data
            fields=dict(root_pose=d.root_pose_w,root_velocity=d.root_vel_w)
            if k=='articulation':
                fields.update(joint_position=d.joint_pos,joint_velocity=d.joint_vel)
            st[k][name]={n:as_tensor(x).clone() for n,x in fields.items()}
    return st
def extras(core):
    dat=dict(episode=core.episode_length_buf,action=core.action_manager.action,
             prev_action=core.action_manager.prev_action)
    for n,r in core.scene.articulations.items():
        dat[n+'_qref']=r.data.joint_pos_target
        dat[n+'_vref']=r.data.joint_vel_target
    return {n:as_tensor(x).clone() for n,x in dat.items()}
def flat(st,aux):
    return {**aux,**{f'{k}.{n}.{field}':x for k,parts in st.items() for n,v in parts.items() for field,x in v.items()}}
def dump(path,x):
    np.savez(path,**{n:t.cpu().numpy() for n,t in x.items()})
class Fork:
    def __init__(self,core,out):
        self.core,self.out=core,out
        self.st,self.aux=exported(core),extras(core)
        self.ref=flat(self.st,self.aux)
        dump(out/'fork.npz',self.ref)
    def restore(self,key):
        c=self.core
        c.scene.reset_to(self.st)
        aux=self.aux
        c.episode_length_buf.copy_(aux['episode'])
        c.action_manager.action.copy_(aux['action'])
        c.action_manager.prev_action.copy_(aux['prev_action'])
        for n,r in c.scene.articulations.items():
            r.set_joint_position_target_index(target=aux[n+'_qref'])
            r.set_joint_velocity_target_index(target=aux[n+'_vref'])
        c.scene.write_data_to_sim()
        c.sim.forward()
        cur=flat(exported(c),extras(c))
        dump(self.out/(key+'.npz'),cur)
        errors={n:float((cur[n]-t).abs().max().item()) for n,t in self.ref.items()}
        print('RESTORED',key,sorted(errors.items(),key=lambda it:-it[1])[:4],flush=True)
        if not np.isfinite(list(errors.values())).all() or max(errors.values())>1.e-4:
            raise RuntimeError(errors)
        return errors
