"""Anti-tiling for Atelier's materials: a Unity Built-in shader and the Blender node setup.

A tiling texture repeated across a big floor or wall shows a grid from far away. Three fixes, as games use them:

1. **Macro variation**: big soft noise makes some areas lighter or darker, and a second, much larger copy of the
   texture is blended in. Cheap, and safe on every surface, bricks and tiles included.
2. **Hex tiling** (Mikkelsen, "Practical Real-Time Hex-Tiling", JCGT 2022): the surface is split into small
   hexagons; each takes the texture from a random place (and turn) and the three around each point are blended.
   The grid disappears, but on bricks, tiles, planks and cobbles it breaks the joints: use macro only there.
3. **Variation mix**: a second version of the material (made with *Variations*) is blended in by big noise.

Plus **ground grime**: the bottom of walls gets darker, measured in world space, so it follows the building.
"""

from __future__ import annotations

import hashlib
import re

SHADER_NAME = "Atelier/Anti-Tiling Standard"
SHADER_FILE = "AtelierAntiTiling.shader"
SHADER_GUID = hashlib.md5(b"atelier-antitile-standard-shader-v1").hexdigest()

# Joints that hex tiling would cut through: these get macro variation only by default.
_PATTERNED = re.compile(r"\b(bricks?|brickwork|tiles?|tiled|cobbles?|cobblestones?|paving|pavers?|planks?|floorboards?|"
                        r"parquet|shingles?|roof|roofing|blocks?|grates?|grating|grid|fence|panels?|mosaic|herringbone|"
                        r"chevron|ashlar|masonry|decking)\b", re.I)


def auto_mode(*texts: str | None) -> str:
    """'macro' for patterned surfaces (bricks, tiles, planks), 'hex' for organic ones (ground, rock, plaster)."""
    text = re.sub(r"[_\-.]+", " ", " ".join(t for t in texts if t))
    return "macro" if _PATTERNED.search(text) else "hex"


UNITY_SHADER = r'''// Made by Atelier. Anti-tiling version of Unity's Standard shader (Built-in render pipeline, VRChat worlds).
// Hex tiling: Mikkelsen, "Practical Real-Time Hex-Tiling", JCGT 2022. Macro variation, a variation mix and
// ground grime on top. Every part can be switched off in the material.
Shader "Atelier/Anti-Tiling Standard"
{
    Properties
    {
        _Color ("Colour", Color) = (1,1,1,1)
        _MainTex ("Albedo", 2D) = "white" {}
        [Normal] _BumpMap ("Normal map", 2D) = "bump" {}
        _BumpScale ("Normal strength", Float) = 1
        _MetallicGlossMap ("Metallic (R) Smoothness (A)", 2D) = "black" {}
        _Metallic ("Metallic (no map)", Range(0,1)) = 0
        _Glossiness ("Smoothness (no map)", Range(0,1)) = 0.4
        _GlossMapScale ("Smoothness scale", Range(0,1)) = 1
        _OcclusionMap ("Occlusion", 2D) = "white" {}
        _OcclusionStrength ("Occlusion strength", Range(0,1)) = 1
        [Toggle] _HasMetalMap ("Has metallic map", Float) = 0

        [Header(Hex tiling  (off for bricks tiles planks))]
        [Toggle(_HEXTILE)] _HexTile ("Hex tiling", Float) = 1
        _HexScale ("Hexagons per texture repeat", Range(0.25, 4)) = 1
        _HexRotate ("Random turn (0 for wood grain)", Range(0, 1)) = 1
        _HexContrast ("Blend sharpness", Range(0.01, 1)) = 0.5

        [Header(Macro variation)]
        [Toggle(_MACRO)] _Macro ("Macro variation", Float) = 1
        _MacroScale ("Noise size (repeats)", Range(1, 64)) = 8
        _MacroStrength ("Light and dark", Range(0, 1)) = 0.3
        _MacroDetail ("Large copy blend", Range(0, 1)) = 0.35
        _MacroDetailScale ("Large copy size", Range(2, 16)) = 5.7

        [Header(Variation mix  (a second version of the material))]
        [Toggle(_VARIATION)] _Variation ("Mix a variation", Float) = 0
        _MainTex2 ("Albedo B", 2D) = "white" {}
        [Normal] _BumpMap2 ("Normal B", 2D) = "bump" {}
        _MetallicGlossMap2 ("Metallic Smoothness B", 2D) = "black" {}
        _OcclusionMap2 ("Occlusion B", 2D) = "white" {}
        _VariationScale ("Patch size (repeats)", Range(1, 32)) = 4
        _VariationAmount ("How much B", Range(0, 1)) = 0.5
        _VariationEdge ("Patch edge softness", Range(0.01, 0.5)) = 0.15

        [Header(Ground grime  (world space))]
        [Toggle(_GROUNDGRIME)] _GroundGrime ("Darker near the ground", Float) = 0
        _GrimeColor ("Grime colour", Color) = (0.35, 0.3, 0.25, 1)
        _GrimeGround ("Ground height (world Y)", Float) = 0
        _GrimeHeight ("Grime height (metres)", Range(0.05, 5)) = 0.8
        _GrimeStrength ("Grime strength", Range(0, 1)) = 0.6
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        LOD 300

        CGPROGRAM
        #pragma surface surf Standard fullforwardshadows addshadow
        #pragma target 3.5
        #pragma shader_feature_local _HEXTILE
        #pragma shader_feature_local _MACRO
        #pragma shader_feature_local _VARIATION
        #pragma shader_feature_local _GROUNDGRIME
        #include "UnityStandardUtils.cginc"

        sampler2D _MainTex, _BumpMap, _MetallicGlossMap, _OcclusionMap;
        sampler2D _MainTex2, _BumpMap2, _MetallicGlossMap2, _OcclusionMap2;
        fixed4 _Color, _GrimeColor;
        half _BumpScale, _Metallic, _Glossiness, _GlossMapScale, _OcclusionStrength, _HasMetalMap;
        half _HexScale, _HexRotate, _HexContrast;
        half _MacroScale, _MacroStrength, _MacroDetail, _MacroDetailScale;
        half _VariationScale, _VariationAmount, _VariationEdge;
        half _GrimeGround, _GrimeHeight, _GrimeStrength;

        struct Input
        {
            float2 uv_MainTex;
            float3 worldPos;
        };

        struct Surf { half3 albedo; half3 normal; half metal; half smooth; half occl; };

        float2 hash2(float2 p)
        {
            float2 r = mul(float2x2(127.1, 311.7, 269.5, 183.3), p);
            return frac(sin(r) * 43758.5453);
        }

        float vnoise(float2 p)
        {
            float2 i = floor(p), f = frac(p);
            f = f * f * (3 - 2 * f);
            float a = hash2(i).x, b = hash2(i + float2(1, 0)).x, c = hash2(i + float2(0, 1)).x, d = hash2(i + 1).x;
            return lerp(lerp(a, b, f.x), lerp(c, d, f.x), f.y);
        }

        float fbm(float2 p)
        {
            return vnoise(p) * 0.57 + vnoise(p * 2.03 + 17.1) * 0.29 + vnoise(p * 4.01 + 31.7) * 0.14;
        }

        Surf sampleSet(sampler2D a, sampler2D n, sampler2D m, sampler2D o, float2 uv, float2 dx, float2 dy, float2x2 rot)
        {
            Surf s;
            s.albedo = tex2Dgrad(a, uv, dx, dy).rgb;
            half3 nn = UnpackScaleNormal(tex2Dgrad(n, uv, dx, dy), _BumpScale);
            nn.xy = mul(transpose(rot), nn.xy);          // the picture was turned: turn its normals back
            s.normal = nn;
            half4 mg = tex2Dgrad(m, uv, dx, dy);
            s.metal = _HasMetalMap > 0.5 ? mg.r : _Metallic;
            s.smooth = _HasMetalMap > 0.5 ? mg.a * _GlossMapScale : _Glossiness;
            s.occl = tex2Dgrad(o, uv, dx, dy).g;
            return s;
        }

        Surf mixSurf(Surf a, Surf b, half t)
        {
            Surf s;
            s.albedo = lerp(a.albedo, b.albedo, t);
            s.normal = lerp(a.normal, b.normal, t);
            s.metal = lerp(a.metal, b.metal, t);
            s.smooth = lerp(a.smooth, b.smooth, t);
            s.occl = lerp(a.occl, b.occl, t);
            return s;
        }

        Surf sampleTiled(sampler2D a, sampler2D n, sampler2D m, sampler2D o, float2 uv)
        {
            float2 dx = ddx(uv), dy = ddy(uv);
        #if defined(_HEXTILE)
            // triangle grid (hexagon centres at its vertices)
            float2 st = uv * _HexScale * 3.4641016;           // 2 * sqrt(3)
            float2 sk = float2(st.x - 0.57735027 * st.y, 1.15470054 * st.y);
            float2 base = floor(sk);
            float3 t = float3(frac(sk), 0);
            t.z = 1.0 - t.x - t.y;
            float s = step(0.0, -t.z);
            float s2 = 2.0 * s - 1.0;
            float3 w = float3(-t.z * s2, s - t.y * s2, s - t.x * s2);
            float2 v1 = base + float2(s, s), v2 = base + float2(s, 1.0 - s), v3 = base + float2(1.0 - s, s);
            float2 h1 = hash2(v1), h2 = hash2(v2), h3 = hash2(v3);
            float a1 = (h1.y - 0.5) * 6.2831853 * _HexRotate, a2 = (h2.y - 0.5) * 6.2831853 * _HexRotate, a3 = (h3.y - 0.5) * 6.2831853 * _HexRotate;
            float2x2 r1 = float2x2(cos(a1), -sin(a1), sin(a1), cos(a1));
            float2x2 r2 = float2x2(cos(a2), -sin(a2), sin(a2), cos(a2));
            float2x2 r3 = float2x2(cos(a3), -sin(a3), sin(a3), cos(a3));
            Surf c1 = sampleSet(a, n, m, o, mul(r1, uv) + h1 * 7.0, mul(r1, dx), mul(r1, dy), r1);
            Surf c2 = sampleSet(a, n, m, o, mul(r2, uv) + h2 * 7.0, mul(r2, dx), mul(r2, dy), r2);
            Surf c3 = sampleSet(a, n, m, o, mul(r3, uv) + h3 * 7.0, mul(r3, dx), mul(r3, dy), r3);
            // weight by the triangle position, sharpened by each sample's brightness (keeps contrast)
            float3 lum = float3(dot(c1.albedo, 0.333), dot(c2.albedo, 0.333), dot(c3.albedo, 0.333));
            float k = lerp(1.0, 12.0, _HexContrast);
            float3 W = pow(max(w, 1e-4) * (0.6 + 0.8 * lum), k);
            W /= (W.x + W.y + W.z);
            Surf r;
            r.albedo = c1.albedo * W.x + c2.albedo * W.y + c3.albedo * W.z;
            r.normal = normalize(c1.normal * W.x + c2.normal * W.y + c3.normal * W.z);
            r.metal = c1.metal * W.x + c2.metal * W.y + c3.metal * W.z;
            r.smooth = c1.smooth * W.x + c2.smooth * W.y + c3.smooth * W.z;
            r.occl = c1.occl * W.x + c2.occl * W.y + c3.occl * W.z;
            return r;
        #else
            return sampleSet(a, n, m, o, uv, dx, dy, float2x2(1, 0, 0, 1));
        #endif
        }

        void surf(Input IN, inout SurfaceOutputStandard o)
        {
            float2 uv = IN.uv_MainTex;
            Surf s = sampleTiled(_MainTex, _BumpMap, _MetallicGlossMap, _OcclusionMap, uv);
        #if defined(_VARIATION)
            float vm = fbm(uv / max(_VariationScale, 0.01) * 1.7 + 41.3);
            float vt = smoothstep(1.0 - _VariationAmount - _VariationEdge, 1.0 - _VariationAmount + _VariationEdge, vm);
            if (vt > 0.001)
            {
                Surf b = sampleTiled(_MainTex2, _BumpMap2, _MetallicGlossMap2, _OcclusionMap2, uv);
                s = mixSurf(s, b, vt);
            }
        #endif
        #if defined(_MACRO)
            // a much larger, turned copy of the texture (its colour relative to the texture's average)
            float2 big = mul(float2x2(0.8, -0.6, 0.6, 0.8), uv) / _MacroDetailScale + 0.37;
            half3 avg = tex2Dlod(_MainTex, float4(0.5, 0.5, 0, 12)).rgb;
            half3 large = tex2Dlod(_MainTex, float4(big, 0, 6)).rgb;   // blurred: colour drift, not a second pattern
            s.albedo *= lerp(1.0, clamp(large / max(avg, 0.02), 0.5, 1.6), _MacroDetail);
            // big soft light and dark areas
            float mn = fbm(uv * 2.0 / _MacroScale + 7.7);
            s.albedo *= lerp(1.0, 0.65 + 0.7 * mn, _MacroStrength);
            s.smooth *= lerp(1.0, 0.8 + 0.4 * mn, _MacroStrength);
        #endif
        #if defined(_GROUNDGRIME)
            float gy = saturate(1.0 - (IN.worldPos.y - _GrimeGround) / _GrimeHeight);
            float gn = 0.6 + 0.8 * fbm(IN.worldPos.xz * 1.7 + IN.worldPos.y * 3.1);
            float g = saturate(gy * gy * gn) * _GrimeStrength;
            s.albedo = lerp(s.albedo, s.albedo * _GrimeColor.rgb, g);
            s.smooth *= 1.0 - g * 0.6;
        #endif
            o.Albedo = s.albedo * _Color.rgb;
            o.Normal = s.normal;
            o.Metallic = s.metal;
            o.Smoothness = s.smooth;
            o.Occlusion = lerp(1.0, s.occl, _OcclusionStrength);
            o.Alpha = 1;
        }
        ENDCG
    }
    FallBack "Standard"
}
'''

SHADER_META = f"""fileFormatVersion: 2
guid: {SHADER_GUID}
ShaderImporter:
  externalObjects: {{}}
  defaultTextures: []
  nonModifiableTextures: []
  userData:
  assetBundleName:
  assetBundleVariant:
"""


def unity_antitile_material(name: str, guids: dict[str, str | None], *, mode: str, tiling: float = 1.0,
                            variation: dict[str, str | None] | None = None) -> str:
    """A .mat for the anti-tiling shader. ``mode`` is 'hex' or 'macro'; ``variation`` the B set's texture guids."""
    def tex(prop: str, guid: str | None) -> list[str]:
        ref = f"{{fileID: 2800000, guid: {guid}, type: 3}}" if guid else "{fileID: 0}"
        return [f"    - {prop}:", f"        m_Texture: {ref}", f"        m_Scale: {{x: {tiling:g}, y: {tiling:g}}}",
                "        m_Offset: {x: 0, y: 0}"]
    variation = variation or {}
    kw = ["_MACRO"] + (["_HEXTILE"] if mode == "hex" else []) + (["_VARIATION"] if variation.get("albedo") else [])
    texs = (tex("_MainTex", guids.get("albedo")) + tex("_BumpMap", guids.get("normal"))
            + tex("_MetallicGlossMap", guids.get("metallic_smoothness")) + tex("_OcclusionMap", guids.get("occlusion"))
            + tex("_MainTex2", variation.get("albedo")) + tex("_BumpMap2", variation.get("normal"))
            + tex("_MetallicGlossMap2", variation.get("metallic_smoothness"))
            + tex("_OcclusionMap2", variation.get("occlusion")))
    floats = {"_BumpScale": 1, "_Metallic": 0, "_Glossiness": 0.4, "_GlossMapScale": 1, "_OcclusionStrength": 1,
              "_HasMetalMap": 1 if guids.get("metallic_smoothness") else 0,
              "_HexTile": 1 if mode == "hex" else 0, "_HexScale": 1, "_HexRotate": 1, "_HexContrast": 0.5,
              "_Macro": 1, "_MacroScale": 8, "_MacroStrength": 0.3, "_MacroDetail": 0.35, "_MacroDetailScale": 5.7,
              "_Variation": 1 if variation.get("albedo") else 0, "_VariationScale": 4, "_VariationAmount": 0.5,
              "_VariationEdge": 0.15, "_GroundGrime": 0, "_GrimeGround": 0, "_GrimeHeight": 0.8, "_GrimeStrength": 0.6}
    lines = ["%YAML 1.1", "%TAG !u! tag:unity3d.com,2011:", "--- !u!21 &2100000", "Material:", "  serializedVersion: 8",
             "  m_ObjectHideFlags: 0", "  m_CorrespondingSourceObject: {fileID: 0}", "  m_PrefabInstance: {fileID: 0}",
             "  m_PrefabAsset: {fileID: 0}", f"  m_Name: {name}",
             f"  m_Shader: {{fileID: 4800000, guid: {SHADER_GUID}, type: 3}}",
             f"  m_ValidKeywords: [{', '.join(kw)}]", "  m_InvalidKeywords: []", "  m_LightmapFlags: 4",
             "  m_EnableInstancingVariants: 0", "  m_DoubleSidedGI: 0", "  m_CustomRenderQueue: -1",
             "  stringTagMap: {}", "  disabledShaderPasses: []", "  m_SavedProperties:", "    serializedVersion: 3",
             "    m_TexEnvs:", *texs, "    m_Ints: []", "    m_Floats:",
             *[f"    - {k}: {v:g}" for k, v in floats.items()], "    m_Colors:",
             "    - _Color: {r: 1, g: 1, b: 1, a: 1}", "    - _GrimeColor: {r: 0.35, g: 0.3, b: 0.25, a: 1}",
             "  m_BuildTextureStacks: []", ""]
    return "\n".join(lines)


# Blender: built by the material script when ANTI_TILING is on. Offsets only (no turn) so the normal map stays
# right without extra maths; the three samples are blended by the triangle weights, sharpened.
BLENDER_HEX = r'''

def hex_group():
    """Node group: UV -> three randomly shifted UVs and their weights (hex tiling, Mikkelsen 2022)."""
    g = bpy.data.node_groups.get("Atelier Hex Tiling")
    if g:
        return g
    g = bpy.data.node_groups.new("Atelier Hex Tiling", "ShaderNodeTree")
    io = g.interface
    io.new_socket("UV", in_out="INPUT", socket_type="NodeSocketVector")
    io.new_socket("Hex size", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 1.0
    io.new_socket("Sharpness", in_out="INPUT", socket_type="NodeSocketFloat").default_value = 6.0
    for i in (1, 2, 3):
        io.new_socket(f"UV {i}", in_out="OUTPUT", socket_type="NodeSocketVector")
    for i in (1, 2, 3):
        io.new_socket(f"Weight {i}", in_out="OUTPUT", socket_type="NodeSocketFloat")
    N, L = g.nodes, g.links
    gi = N.new("NodeGroupInput"); go = N.new("NodeGroupOutput"); go.location = (1800, 0)

    def math(op, a, b=None, x=0, y=0):
        n = N.new("ShaderNodeMath"); n.operation = op; n.location = (x, y)
        for idx, v in ((0, a), (1, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[idx].default_value = v
            else:
                L.new(v, n.inputs[idx])
        return n.outputs[0]

    sep = N.new("ShaderNodeSeparateXYZ"); sep.location = (-200, 0)
    L.new(gi.outputs["UV"], sep.inputs[0])
    k = math("MULTIPLY", gi.outputs["Hex size"], 3.4641016, 0, 200)
    sx = math("MULTIPLY", sep.outputs[0], k, 150, 100)
    sy = math("MULTIPLY", sep.outputs[1], k, 150, -100)
    kx = math("SUBTRACT", sx, math("MULTIPLY", sy, 0.57735027, 300, -100), 450, 100)
    ky = math("MULTIPLY", sy, 1.15470054, 450, -100)
    bx, by = math("FLOOR", kx, None, 600, 150), math("FLOOR", ky, None, 600, -150)
    fx, fy = math("FRACT", kx, None, 600, 50), math("FRACT", ky, None, 600, -50)
    tz = math("SUBTRACT", math("SUBTRACT", 1.0, fx, 750, 50), fy, 900, 0)
    s = math("LESS_THAN", tz, 0.0, 1050, 0)
    s2 = math("SUBTRACT", math("MULTIPLY", s, 2.0, 1150, 0), 1.0, 1250, 0)
    w1 = math("MULTIPLY", math("MULTIPLY", tz, -1.0, 1150, 200), s2, 1300, 200)
    w2 = math("SUBTRACT", s, math("MULTIPLY", fy, s2, 1150, -200), 1300, -200)
    w3 = math("SUBTRACT", s, math("MULTIPLY", fx, s2, 1150, -300), 1300, -300)
    one_s = math("SUBTRACT", 1.0, s, 1150, -400)
    verts = ((s, s), (s, one_s), (one_s, s))
    ws = []
    for i, ((ox, oy), w) in enumerate(zip(verts, (w1, w2, w3)), 1):
        vx, vy = math("ADD", bx, ox, 1400, 300 - i * 150), math("ADD", by, oy, 1400, 250 - i * 150)
        comb = N.new("ShaderNodeCombineXYZ"); comb.location = (1500, 300 - i * 150)
        L.new(vx, comb.inputs[0]); L.new(vy, comb.inputs[1])
        noise = N.new("ShaderNodeTexWhiteNoise"); noise.noise_dimensions = "3D"; noise.location = (1600, 300 - i * 150)
        L.new(comb.outputs[0], noise.inputs["Vector"])
        shift = N.new("ShaderNodeVectorMath"); shift.operation = "MULTIPLY_ADD"; shift.location = (1700, 300 - i * 150)
        L.new(noise.outputs["Color"], shift.inputs[0]); shift.inputs[1].default_value = (7.0, 7.0, 0.0)
        L.new(gi.outputs["UV"], shift.inputs[2])
        L.new(shift.outputs[0], go.inputs[f"UV {i}"])
        ws.append(math("POWER", math("MAXIMUM", w, 0.0001, 1450, -400 - i * 80), gi.outputs["Sharpness"], 1550, -400 - i * 80))
    total = math("ADD", math("ADD", ws[0], ws[1], 1650, -500), ws[2], 1700, -550)
    for i, w in enumerate(ws, 1):
        L.new(math("DIVIDE", w, total, 1750, -400 - i * 80), go.inputs[f"Weight {i}"])
    return g


def hex_sample(nt, hexnode, img, label, x, y):
    """Three Image Texture nodes on the three hex UVs, blended by the weights. Returns the colour socket."""
    acc = None
    for i in (1, 2, 3):
        t = nt.nodes.new("ShaderNodeTexImage"); t.image = img; t.label = f"{label} {i}"; t.location = (x, y - (i - 1) * 260)
        nt.links.new(hexnode.outputs[f"UV {i}"], t.inputs["Vector"])
        sc = nt.nodes.new("ShaderNodeVectorMath"); sc.operation = "SCALE"; sc.location = (x + 300, y - (i - 1) * 260)
        nt.links.new(t.outputs["Color"], sc.inputs[0]); nt.links.new(hexnode.outputs[f"Weight {i}"], sc.inputs["Scale"])
        if acc is None:
            acc = sc.outputs[0]
        else:
            add = nt.nodes.new("ShaderNodeVectorMath"); add.operation = "ADD"; add.location = (x + 450, y - (i - 1) * 260)
            nt.links.new(acc, add.inputs[0]); nt.links.new(sc.outputs[0], add.inputs[1])
            acc = add.outputs[0]
    return acc


def macro_variation(nt, colour_socket, uv_socket, strength, x, y):
    """Big soft light and dark areas over the base colour."""
    noise = nt.nodes.new("ShaderNodeTexNoise"); noise.location = (x, y)
    noise.inputs["Scale"].default_value = 0.35
    noise.inputs["Detail"].default_value = 2.0
    nt.links.new(uv_socket, noise.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange"); ramp.location = (x + 200, y)
    ramp.inputs["From Min"].default_value = 0.38; ramp.inputs["From Max"].default_value = 0.62
    ramp.inputs["To Min"].default_value = 0.6; ramp.inputs["To Max"].default_value = 1.35
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Value"])
    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"; mix.blend_type = "MULTIPLY"; mix.location = (x + 400, y)
    mix.inputs["Factor"].default_value = strength
    nt.links.new(colour_socket, mix.inputs["A"]); nt.links.new(ramp.outputs["Result"], mix.inputs["B"])
    return mix.outputs["Result"]
'''
