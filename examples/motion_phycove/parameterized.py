"""Parameterized 2D motion approximations. Parameters and source keyframes are in objects.json."""

import numpy as np

from motion_api import bbox_center, deepcopy, load_info, load_motion, resolve_contacts, save_motion, time_warp


def move(boxes, delta):
    boxes += np.tile(np.asarray(delta), (1, 2))


def resize(boxes, scale, pivot=(.5, .5)):
    extent = boxes[:, 2:] - boxes[:, :2]
    origin = boxes[:, :2] + extent * pivot
    size = np.maximum(1., extent * scale)
    boxes[:, :2] = origin - size * pivot
    boxes[:, 2:] = boxes[:, :2] + size


def real_contact(scene, target, t, added):
    """Estimate post-impact changes using the observed contact and visible support surface."""
    if scene == "orange_ball_cup_water":
        age = np.maximum(0, t - 9)
        move(target["ball"], np.c_[age*0, -124 * (1 - np.exp(-age/3) * np.cos(age*.65))])
    elif scene == "orange_ball_ramp_collision":
        # Continue the driver along the incoming line after removing its collision partner.
        ball = target["ball"]
        velocity = (bbox_center(ball[36]) - bbox_center(ball[34])) / 2
        ball[37:] = ball[36] + np.arange(1, len(ball)-36)[:, None] * np.tile(velocity, 2)
    elif scene == "basketball_trash_bin_drop":
        age = np.maximum(0, t-54)
        y = 4 * (127 - 53 * np.abs(np.sin(np.pi * np.maximum(age-2, 0)/13)) * np.exp(-age/20))
        ball = target["basketball"]
        move(ball, np.c_[-3*age, np.where(age >= 2, y-bbox_center(ball)[:, 1], 0)])
    elif scene == "orange_ball_ramp_sponge":
        age = np.maximum(0, t-48)
        move(target["ball"], np.c_[np.where(t>=48, 36-104*np.sin(age*.36)*np.exp(-age/14), 0), age*0])
    else:
        drops = {
            "apple_drop_cot_package": ("apple", 43, 48),
            "bottle_notebook_cushion": ("bottle", 38, 32),
            "orange_ball_book_bounce": ("ball", 18, 35),
            "capybara_plush_drop": ("small", 27, -38 if added else 188),
            "plush_chair_cushion_drop": ("toy", 20, 33),
            "pingpong_paddle_tissue_packet": ("ball", 13, 22),
            "sink_bottle_water_removal": ("bottle", 53, 36),
            "sink_bottle_water_pair": ("bottle", 54, 28),
        }
        if scene in drops:
            key, contact, dy = drops[scene]
            age = np.maximum(0, t-contact)
            move(target[key], np.c_[age*0, dy * (1 - np.exp(-age/3) * np.cos(age*.41))])


def impact(xy):
    """First major deceleration or direction reversal after launch."""
    v = np.diff(xy, axis=0)
    speed = np.linalg.norm(v, axis=1)
    if len(speed) < 2 or speed.max() < 1:
        return 0
    sharp = (np.sum(v[:-1]*v[1:], axis=1) < .45*speed[:-1]**2) & (speed[:-1] > .22*speed.max())
    return int(np.flatnonzero(sharp)[0]+1) if sharp.any() else int(np.argmax(speed)+1)


def change(source, plan):
    target = deepcopy(source)
    start, keys = plan["start"], plan["keys"]
    op, ratio = plan["operation"], plan["factor"]
    t = np.arange(len(source[keys[0]])-start, dtype=float)
    if op in ("add", "remove"):
        if op == "remove":
            for key in keys:
                target[key][start:] = np.nan
        else:
            for key, points in plan["placements"].items():
                frames, *coords = np.asarray(points).T
                target[key][start:] = np.column_stack([np.interp(t+start, frames, col) for col in coords])
        real_contact(plan["scene"], target, t, op == "add")
        return target

    first = source[keys[0]][start:]
    centers = bbox_center(first)
    onset = impact(centers)
    age = np.maximum(0., t-onset)
    # Mechanical parameters are mapped to image motion, without claiming a metric simulation.
    for j, key in enumerate(keys):
        old, new = source[key][start:], target[key][start:]
        xy = bbox_center(old)
        size = np.median(old[:, 2:]-old[:, :2], axis=0)
        if op in ("speed", "gravity", "launch"):
            rate = np.sqrt(ratio) if op == "gravity" else ratio
            if op == "gravity" and ratio == 0:
                v = (xy[min(2,len(xy)-1)]-xy[0]) / 2
                new[:] = old[0] + t[:, None] * np.tile(v, 2)
            elif op == "launch":
                travel = np.linalg.norm(np.diff(xy,axis=0),axis=1)
                new[:] = time_warp(old, t + np.minimum(t,12)*ratio*size[0]/(24*max(1,travel.max())))
            else:
                new[:] = time_warp(old, rate*t)
        elif op == "flow":
            if ratio == 0 and j == 0:
                new[:] = np.nan
            elif j == 0:
                resize(new, [np.clip(np.sqrt(ratio), .2, 3), 1.], (.5, 0))
            else:
                new[:] = time_warp(old, t*np.sqrt(ratio))
        elif op == "wind":
            new[:] = time_warp(old, t*ratio)
            resize(new, [np.clip(.6 + .4*ratio, .5, 1.5), 1], (0, .5))
        elif op == "height":
            if j == 0:
                resize(new, [1.,ratio], (.5,1))
            else:
                gap = np.abs(xy[:,0]-centers[:,0])
                bump = np.exp(-(gap / np.maximum(1,first[:,2]-first[:,0]))**2)
                move(new, np.c_[0*t, (1-ratio)*(first[:,3]-first[:,1])*bump])
        elif op == "release":
            move(new, (np.sqrt(ratio)-1)*(xy-xy.mean(0)))
        elif op.startswith("aim"):
            offset = np.clip(ratio*6, -2., 2.) * size[0]
            if "contact offset" in plan["instruction"]:
                offset = ratio * size[0] / .057
            delta = offset * np.minimum(1, t/max(1,onset))
            move(new, np.c_[0*t,-delta] if op == "aim_up" else np.c_[delta,0*t])
        elif op == "spin":
            # A box cannot encode orientation. Model lateral drift after contact.
            move(new, np.c_[np.log(ratio)*size[0]*(1-np.exp(-age/14)),0*t])
        elif op == "restitution":
            # Scale outgoing excursions around the first impact.
            move(new, np.where((t>onset)[:,None], (np.clip(ratio,0,2.2)-1)*(xy-xy[onset]),0))
        elif op in ("drag", "viscosity"):
            # Effective resistance changes the distance traveled as motion decays.
            resistance = np.clip((ratio+.03)**.25,.2,4.)
            rate = 1/resistance
            new[:] = time_warp(old, t*rate)
            move(new, (bbox_center(new)-xy[0])*(rate**.4-1))
            if op == "viscosity" and j == 0:
                resize(new, [1/np.sqrt(resistance), 1], (.5,0))
        elif op == "stiffness":
            frequency = np.clip(np.sqrt(ratio), .2, 4.)
            new[:] = time_warp(old, t + (frequency-1)*age)
            if j == 0:
                # Approximate deformation relative to the undeformed bounds.
                ext = new[:,2:] - new[:,:2]
                strain = (ext - ext[0]) / ext[0]
                scale = np.clip(1 + strain*(1/frequency-1), .55, 1.75)
                resize(new, scale)
        elif op in ("mass","density"):
            # Compare impulses against an equal effective reference mass. A heavier
            # striker retains more velocity while a heavier receiver moves less.
            shift = (ratio-1)/(ratio+1)
            if op == "density" and any(w in plan["instruction"] for w in ("water","liquid","coffee","pool")):
                if j:
                    move(new, np.c_[0*t,-shift*size[1]*(1-np.exp(-age/6))])
                else:
                    resize(new, np.c_[np.ones_like(t),1.+.12*shift*(1-np.exp(-age/6))], (.5,1))
            elif np.linalg.norm(centers[onset]-centers[0]) > 5 and onset:
                if j == 0:
                    v = (centers[onset]-centers[max(0,onset-3)])/min(3,onset)
                    delta = np.minimum(age, 8)[:, None]*v - (xy-xy[onset])
                    move(new, np.where((age>0)[:, None], shift*delta, 0))
                else:
                    move(new, np.where((age>0)[:,None], shift*(xy-xy[onset]), 0))
            else:
                move(new, -shift*(xy-xy[0]))
        else:
            raise ValueError(op)
    return target


save_motion(resolve_contacts(change(load_motion(), load_info()["edit"])))
