"""Research branch for this Isaac Lab version. Keep installed builders untouched."""
def install():
    from maniparena_sim.task.builders.buttons_contact_builder import ButtonsContactBuilder
    original=ButtonsContactBuilder.finalize
    def single_body(self,*args,**kwargs):
        task=original(self,*args,**kwargs)
        for i,b in enumerate(task.buttons):
            sensor=getattr(task.scene_config,f'button_{i}_contact_sensor')
            sensor.prim_path=b.get_prim_path()
            sensor.filter_prim_paths_expr=['{ENV_REGEX_NS}/Robot/'+side+'_arm_gripper_'+link+'_link'
                       for side in ('left','right') for link in ('base','motor','camera_base','left','right')]
            print('BUTTON_MEASUREMENT',i,sensor.prim_path,flush=True)
        return task
    ButtonsContactBuilder.finalize=single_body
