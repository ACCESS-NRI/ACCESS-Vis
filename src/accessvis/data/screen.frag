
in vec4 vColour;
in vec3 vVertex;
in vec2 vTexCoord; // scale 0 .. 1
uniform vec4 uViewport;

//Custom uniform
uniform sampler2D uTexture;
uniform float scale = 0.5; // Scale down to half the width/height of the box
uniform vec2 offset = vec2(0,0);
uniform vec4 background = vec4(0,0,0,0);
uniform float uOpacity;

out vec4 outColour;

void main(void)
{
  ivec2 textureSize2d = textureSize(uTexture,0);
  vec2 size;
  //Scale to width
  if (scale < 0.0)
    size = vec2(-1/scale, uViewport.w*float(textureSize2d.x) / (-scale*float(textureSize2d.y)*uViewport.z));
  else
  //Scale to height
    size = vec2(uViewport.z*float(textureSize2d.y) / (scale*float(textureSize2d.x)*uViewport.w), 1/scale);

  vec2 texCoord = vTexCoord * size;
  texCoord.y = 1-texCoord.y;

  texCoord.x += (1 - size.x) * offset.x;
  texCoord.y += (size.y - 1) * offset.y;
  
  if (texCoord.x >= 0.0 && texCoord.y >= 0.0 && texCoord.x <= 1.0 && texCoord.y <= 1.0)
    outColour = texture(uTexture, texCoord);
  else
    discard; //OOB

  //Blend with background
  outColour.a *= uOpacity;
  if (outColour.a < 1.0 && background.a > 0.0)
    outColour = mix(outColour, background, 1.0-outColour.a);

  //Discard transparent to skip depth write
  //This fixes depth buffer output interfering with other objects
  // in transparent areas
  if (outColour.a <= 0.1)
    discard;
}

