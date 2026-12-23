"""Materials for moving water. They read the 'flow' UV map: metres across, metres along the fall."""


def falling_water(name, across=1.0, along=.05, cover=.45, fade=0.0):
    """Clear water that breaks into bright aerated strands. cover is the share of the sheet that is white."""
    import bpy
    m = bpy.data.materials.new(name); m.use_nodes = True
    t = m.node_tree; N, L = t.nodes.new, t.links.new
    uv = N('ShaderNodeUVMap'); uv.uv_map = 'flow'

    def noise(sx, sy, detail, rough):
        mp, n = N('ShaderNodeMapping'), N('ShaderNodeTexNoise')
        mp.inputs['Scale'].default_value = (sx, sy, 1); n.inputs['Scale'].default_value = 1
        n.inputs['Detail'].default_value = detail; n.inputs['Roughness'].default_value = rough
        L(uv.outputs[0], mp.inputs[0]); L(mp.outputs[0], n.inputs['Vector']); return n.outputs[0]

    add = N('ShaderNodeMath'); add.operation = 'MULTIPLY_ADD'
    L(noise(across, along, 8, .68), add.inputs[0]); add.inputs[1].default_value = .72
    k = N('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = .28
    L(noise(across * .22, along * 2.5, 4, .5), k.inputs[0]); L(k.outputs[0], add.inputs[2])
    ramp = N('ShaderNodeValToRGB'); e = ramp.color_ramp.elements
    mid = .62 - .24 * cover
    e[0].position, e[1].position = mid - .10, mid + .10
    e[0].color = (.03, .03, .03, 1); e[1].color = (.96, .96, .96, 1)
    L(add.outputs[0], ramp.inputs[0])
    clear, white, trans, gloss = (N('ShaderNodeBsdf' + a) for a in ('Transparent', 'Diffuse', 'Translucent', 'Glossy'))
    white.inputs[0].default_value = trans.inputs[0].default_value = (.90, .95, .97, 1)
    gloss.inputs['Roughness'].default_value = .15
    a, b, c = (N('ShaderNodeMixShader') for _ in range(3))
    a.inputs[0].default_value = .5; b.inputs[0].default_value = .12
    L(white.outputs[0], a.inputs[1]); L(trans.outputs[0], a.inputs[2])
    L(a.outputs[0], b.inputs[1]); L(gloss.outputs[0], b.inputs[2])
    L(ramp.outputs[0], c.inputs[0]); L(clear.outputs[0], c.inputs[1]); L(b.outputs[0], c.inputs[2])
    L(c.outputs[0], t.nodes['Material Output'].inputs[0])
    return m


def foam_material():
    """White water where a fall lands: dense at the foot, thinning to lace as it spreads. UV is across, outwards."""
    import bpy
    m = bpy.data.materials.new('Foam'); m.use_nodes = True
    t = m.node_tree; N, L = t.nodes.new, t.links.new

    def maths(op, a, b):
        n = N('ShaderNodeMath'); n.operation = op
        for k, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L(v, n.inputs[k])
        return n.outputs[0]

    def noise(scale, detail):
        n = N('ShaderNodeTexNoise'); n.inputs['Scale'].default_value = scale; n.inputs['Detail'].default_value = detail
        n.inputs['Roughness'].default_value = .68; L(geo.outputs['Position'], n.inputs['Vector']); return n.outputs[0]

    geo, uv, sep = N('ShaderNodeNewGeometry'), N('ShaderNodeUVMap'), N('ShaderNodeSeparateXYZ')
    uv.uv_map = 'flow'; L(uv.outputs[0], sep.inputs[0])
    edge = maths('SUBTRACT', 1.0, maths('POWER', maths('ABSOLUTE', sep.outputs[0], 0), 2.2))
    out = maths('POWER', maths('SUBTRACT', 1.0, sep.outputs[1]), 1.5)
    body = maths('MULTIPLY', edge, out)                         # 1 at the foot of the fall, 0 at the rim
    lace = maths('ADD', maths('MULTIPLY', noise(.16, 9), .7), maths('MULTIPLY', noise(.035, 4), .3))
    a = maths('MULTIPLY', maths('SUBTRACT', maths('ADD', lace, maths('MULTIPLY', body, .62)), .66), 3.4)
    clamp = N('ShaderNodeClamp'); L(a, clamp.inputs[0])
    clear, white, mix = N('ShaderNodeBsdfTransparent'), N('ShaderNodeBsdfDiffuse'), N('ShaderNodeMixShader')
    white.inputs[0].default_value = (.84, .89, .91, 1)
    L(maths('MULTIPLY', clamp.outputs[0], maths('MINIMUM', maths('MULTIPLY', body, 6.0), 1.0)), mix.inputs[0])
    L(clear.outputs[0], mix.inputs[1]); L(white.outputs[0], mix.inputs[2])
    L(mix.outputs[0], t.nodes['Material Output'].inputs[0])
    return m
