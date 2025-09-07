import numpy as np
import warnings





def track_partial_success(args, env, to_log_to_wandb, total_episodes, total_partial_successes):
    if args.task_name == "put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate":
        print("✅✅✅ Logging partial success for mugs on plates ✅✅✅")
        plate_1_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["plate_1"]]
        plate_2_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["plate_2"]]
        mug_1_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["porcelain_mug_1"]]
        mug_2_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["white_yellow_mug_1"]]

        mug_1_making_contact = env.env.object_states_dict["plate_1"].check_contact(env.env.object_states_dict["porcelain_mug_1"])
        mug_2_making_contact = env.env.object_states_dict["plate_2"].check_contact(env.env.object_states_dict["white_yellow_mug_1"])
        mug_1_is_above = plate_1_pos[2] <= mug_1_pos[2]
        mug_2_is_above = plate_2_pos[2] <= mug_2_pos[2]
        xy_thresh = 0.06
        mug_1_within_relaxed_xy = np.linalg.norm(plate_1_pos[:2] - mug_1_pos[:2]) < xy_thresh
        mug_2_within_relaxed_xy = np.linalg.norm(plate_2_pos[:2] - mug_2_pos[:2]) < xy_thresh
    
        to_log_to_wandb["xy_norm_1"] = np.linalg.norm(plate_1_pos[:2] - mug_1_pos[:2])
        to_log_to_wandb["xy_norm_2"] = np.linalg.norm(plate_2_pos[:2] - mug_2_pos[:2])
        to_log_to_wandb["xy_thresh"] = xy_thresh
        to_log_to_wandb["mug_1_making_contact"] = int(mug_1_making_contact)
        to_log_to_wandb["mug_2_making_contact"] = int(mug_2_making_contact)
        to_log_to_wandb["mug_1_vertical_diff"] = mug_1_pos[2] - plate_1_pos[2]
        to_log_to_wandb["mug_2_vertical_diff"] = mug_2_pos[2] - plate_2_pos[2]

        to_log_to_wandb["partial_success"] = 0
        if mug_1_making_contact and mug_1_is_above and mug_1_within_relaxed_xy:
            to_log_to_wandb["partial_success"] += 0.5
        if mug_2_making_contact and mug_2_is_above and mug_2_within_relaxed_xy:
            to_log_to_wandb["partial_success"] += 0.5
        
        total_partial_successes += to_log_to_wandb["partial_success"]
        to_log_to_wandb["cumulative_partial_success_rate"] = total_partial_successes / total_episodes
    
    elif args.task_name == "put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket":
        print("✅✅✅ Logging partial success for alphabet soup and cream cheese box in basket ✅✅✅")
        alphabet_soup_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["alphabet_soup_1"]]
        cream_cheese_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["cream_cheese_1"]]
        basket_contain_region = env.env.get_object("basket_1_contain_region")
        basket_mat = env.env.sim.data.get_site_xpos("basket_1_contain_region")
        basket_pos = env.env.sim.data.body_xpos[env.env.obj_body_id["basket_1"]]
        alphabet_soup_in_basket = env.env.check_contact(env.env.get_object("basket_1"), env.env.get_object("alphabet_soup_1")) and basket_contain_region.in_box(basket_pos, basket_mat, alphabet_soup_pos)
        cream_cheese_in_basket = env.env.check_contact(env.env.get_object("basket_1"), env.env.get_object("cream_cheese_1")) and basket_contain_region.in_box(basket_pos, basket_mat, cream_cheese_pos)

        to_log_to_wandb["partial_success"] = 0
        if alphabet_soup_in_basket:
            to_log_to_wandb["partial_success"] += 0.5
        if cream_cheese_in_basket:
            to_log_to_wandb["partial_success"] += 0.5
        
        total_partial_successes += to_log_to_wandb["partial_success"]
        to_log_to_wandb["cumulative_partial_success_rate"] = total_partial_successes / total_episodes

    else:
        warnings.warn(f"⚠️⚠️ Unhandled task for partial success logging: {args.task_name}")

    return to_log_to_wandb, total_partial_successes
