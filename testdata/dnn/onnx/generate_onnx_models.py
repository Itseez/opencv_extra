from __future__ import print_function
import torch
from torch.autograd import Variable, Function
import torch.nn.init as init
import torch.nn as nn
import torch.nn.functional as F
import tensorflow as tf # version 2.5.0
import tf2onnx # version 1.9.1
import paddle # version 2.1.1
import numpy as np
import os.path
import onnx
import onnxsim
import google.protobuf.text_format
import io
from typing import Optional, Tuple, Any
from onnx import TensorProto, helper, numpy_helper

def assertExpected(s):
    if not (isinstance(s, str) or (sys.version_info[0] == 2 and isinstance(s, unicode))):
        raise TypeError("assertExpected is strings only")

def assertONNXExpected(binary_pb):
    model_def = onnx.ModelProto.FromString(binary_pb)
    onnx.checker.check_model(model_def)
    # doc_string contains stack trace in it, strip it
    onnx.helper.strip_doc_string(model_def)
    assertExpected(google.protobuf.text_format.MessageToString(model_def, float_format='.15g'))
    return model_def


def export_to_string(model, inputs, version=None, export_params=False):
    f = io.BytesIO()
    with torch.no_grad():
        torch.onnx.export(model, inputs, f, export_params=export_params, opset_version=version)
    return f.getvalue()


def save_data_and_model(name, input, model, version=None, export_params=False):
    model.eval()
    print(name + " input has sizes",  input.shape)
    input_files = os.path.join("data", "input_" + name)
    np.save(input_files, input.data)

    output = model(input)

    print(name + " output has sizes", output.shape)
    print()
    output_files =  os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(output.data))

    models_files = os.path.join("models", name + ".onnx")

    onnx_model_pb = export_to_string(model, input, version, export_params)
    model_def = assertONNXExpected(onnx_model_pb)
    with open(models_files, 'wb') as file:
        file.write(model_def.SerializeToString())

def save_data_and_model_multy_inputs(name, input_list, model, version=None, export_params=False):
    model.eval()

    for index in range(len(input_list)):
        print(name + " input  "+str(index)+" has sizes",  input_list[index].shape)
        input_file = os.path.join("data", "input_" + name + "_" + str(index))
        np.save(input_file, input_list[index].data)

    output = model(*input_list)

    print(name + " output has sizes", output.shape)
    print()
    output_files =  os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(output.data))

    models_files = os.path.join("models", name + ".onnx")

    onnx_model_pb = export_to_string(model, input_list, version, export_params)
    model_def = assertONNXExpected(onnx_model_pb)
    with open(models_files, 'wb') as file:
        file.write(model_def.SerializeToString())

def save_onnx_data_and_model(input, output, name, operation, *args, **kwargs):
    print(name + " input has sizes",  input.shape)
    input_files = os.path.join("data", "input_" + name)
    input = input.astype(np.float32)
    np.save(input_files, input.data)

    print(name + " output has sizes", output.shape)
    print()
    output_files =  os.path.join("data", "output_" + name)
    output = output.astype(np.float32)
    np.save(output_files, np.ascontiguousarray(output.data))

    models_files = os.path.join("models", name + ".onnx")
    X = onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, input.shape)
    Y = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, output.shape)
    node = onnx.helper.make_node(operation, inputs=['input'], outputs=['output'], *args, **kwargs)
    graph = onnx.helper.make_graph([node], name, [X], [Y])
    model = onnx.helper.make_model(graph, producer_name=name)
    onnx.save(model, models_files)

def save_data_and_onnx_model(name, input_np, output_np, onnx_model):
    print(name + " input has sizes",  input_np.shape)
    input_files = os.path.join("data", "input_" + name)
    np.save(input_files, input_np.data)

    print(name + " output has sizes", output_np.shape)
    print()
    output_files =  os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(output_np.data))

    models_files = os.path.join("models", name + ".onnx")

    onnx_model_pb = onnx._serialize(onnx_model)
    model_def = assertONNXExpected(onnx_model_pb)
    with open(models_files, 'wb') as file:
        file.write(model_def.SerializeToString())

def save_data_and_onnx_model_multy_inputs(name, input_list, output_np, onnx_model):
    for index in range(len(input_list)):
        print(name + " input  "+str(index)+" has sizes",  input_list[index].shape)
        input_files = os.path.join("data", "input_" + name + "_" + str(index))
        np.save(input_files, input_list[index])

    print(name + " output has sizes", output_np.shape)
    print()
    output_files =  os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(output_np.data))

    models_files = os.path.join("models", name + ".onnx")

    onnx_model_pb = onnx._serialize(onnx_model)
    model_def = assertONNXExpected(onnx_model_pb)
    with open(models_files, 'wb') as file:
        file.write(model_def.SerializeToString())

def simplify(name, rename=False, **kwargs):
    model, check = onnxsim.simplify(name, **kwargs)
    assert check, "couldn't valide"
    name = name[:-5]
    if rename:
        name += '_optimized'
    onnx.save(model, name + '.onnx')

torch.manual_seed(0)
np.random.seed(0)

input = Variable(torch.randn(1, 3, 10, 9))
max_pool = nn.MaxPool2d(kernel_size=(5,3), stride=3, padding=1, dilation=1)
save_data_and_model("maxpooling", input, max_pool)


input = Variable(torch.randn(1, 3, 10, 10))
conv = nn.Conv2d(3, 5, kernel_size=5, stride=2, padding=1)
save_data_and_model("convolution", input, conv)

input = Variable(torch.randn(1, 3, 10, 10))
deconv = nn.ConvTranspose2d(3, 5, kernel_size=5, stride=2, padding=1)
save_data_and_model("deconvolution", input, deconv)

input = Variable(torch.randn(2, 3))
linear = nn.Linear(3, 4, bias=True)
linear.eval()
save_data_and_model("linear", input, linear)

input = Variable(torch.randn(2, 3, 12, 18))
maxpooling_sigmoid = nn.Sequential(
          nn.MaxPool2d(kernel_size=4, stride=2, padding=(1, 2), dilation=1),
          nn.Sigmoid()
        )
save_data_and_model("maxpooling_sigmoid", input, maxpooling_sigmoid)


input = Variable(torch.randn(1, 3, 10, 20))
conv2 = nn.Sequential(
          nn.Conv2d(3, 6, kernel_size=(5,3), stride=1, padding=1),
          nn.Conv2d(6, 4, kernel_size=5, stride=2, padding=(0,2))
          )
save_data_and_model("two_convolution", input, conv2)

input = Variable(torch.randn(1, 3, 10, 20))
deconv2 = nn.Sequential(
    nn.ConvTranspose2d(3, 6, kernel_size=(5,3), stride=1, padding=1),
    nn.ConvTranspose2d(6, 4, kernel_size=5, stride=2, padding=(0,2))
)
save_data_and_model("two_deconvolution", input, deconv2)

input = Variable(torch.randn(2, 3, 12, 9))
maxpool2 = nn.Sequential(
           nn.MaxPool2d(kernel_size=5, stride=1, padding=0, dilation=1),
           nn.MaxPool2d(kernel_size=3, stride=1, padding=0, dilation=1)
           )
save_data_and_model("two_maxpooling", input, maxpool2)


input = Variable(torch.randn(1, 2, 10, 10))
relu = nn.ReLU(inplace=True)
save_data_and_model("ReLU", input, relu)

class PReLU_slope(nn.Module):
    def __init__(self, *args, **kwargs):
        super(PReLU_slope, self).__init__()

    def forward(self, x):
        return nn.PReLU()(x)

model = PReLU_slope()
input_ = Variable(torch.randn(1, 1, 5, 5, dtype=torch.float32))
save_data_and_model("PReLU_slope", input_, model, export_params=True)
simplify('models/PReLU_slope.onnx', False)


input = Variable(torch.randn(2, 3))
dropout = nn.Dropout()
dropout.eval()
save_data_and_model("dropout", input, dropout)


input = Variable(torch.randn(1, 3, 7, 5))
ave_pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
save_data_and_model("average_pooling", input, ave_pool)

input = torch.randn(2, 4, 2, 3)
batch_norm = nn.BatchNorm2d(4)
batch_norm.eval()
save_data_and_model("batch_norm", input, batch_norm)


class Concatenation(nn.Module):

    def __init__(self):
        super(Concatenation, self).__init__()
        self.squeeze1 = nn.Conv2d(2, 2, kernel_size=1, stride=1, padding=0)
        self.squeeze2 = nn.Conv2d(2, 2, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.squeeze1(x)
        y = self.squeeze2(x)
        return torch.cat([x, y])


input = Variable(torch.randn(1, 2, 2, 2))
model = Concatenation()
model.eval()
save_data_and_model("concatenation", input, model)


class ConcatConstBlob(nn.Module):

    def __init__(self):
        super(ConcatConstBlob, self).__init__()
        self.squeeze = nn.Conv2d(2, 2, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.squeeze(x)
        y = torch.tensor([[[[0.1, -0.2], [-0.3, 0.4]]]], dtype=torch.float32)
        return torch.cat([x, y], axis=1)


input = Variable(torch.randn(1, 2, 2, 2))
model = ConcatConstBlob()
model.eval()
save_data_and_model("concat_const_blob", input, model)


class Mul(nn.Module):

    def __init__(self):
        super(Mul, self).__init__()
        self.squeeze1 = nn.Linear(2, 2, bias=True)

    def forward(self, x):
        x = self.squeeze1(x)
        y = self.squeeze1(x)
        return x * y


input = Variable(torch.randn(2, 2))
model = Mul()
save_data_and_model("mul", input, model)


def save_data_and_model_multy_inputs(name, model, *args, **kwargs):
    for index, input in enumerate(args, start=0):
        input_files = os.path.join("data", "input_" + name + "_" + str(index))
        np.save(input_files, input)

    output = model(*args)
    print(name + " output has sizes", output.shape)
    print()
    output_files =  os.path.join("data", "output_" + name)
    np.save(output_files, output.data)

    models_files = os.path.join("models", name + ".onnx")

    onnx_model_pb = export_to_string(model, (args), version=kwargs.get('version', None), export_params=kwargs.get('export_params', False))
    model_def = assertONNXExpected(onnx_model_pb)
    with open(models_files, 'wb') as file:
        file.write(model_def.SerializeToString())


class MultyInputs(nn.Module):

    def __init__(self):
        super(MultyInputs, self).__init__()
        self.squeeze1 = nn.Conv2d(2, 2, kernel_size=1, stride=1, padding=0)
        self.squeeze2 = nn.Conv2d(2, 2, kernel_size=1, stride=1, padding=0)

    def forward(self, x, y):
        x = self.squeeze1(x)
        y = self.squeeze2(y)
        return x + y

input1 = Variable(torch.randn(1, 2, 2, 2))
input2 = Variable(torch.randn(1, 2, 2, 2))
model = MultyInputs()
save_data_and_model_multy_inputs("multy_inputs", model, input1, input2)

class Flatten(nn.Module):
    def forward(self, x):
        return x.view(-1, 16*5*5)

model = nn.Sequential(
                nn.Conv2d(3,6,5),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(6, 16, 5),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
                Flatten(),
                nn.Linear(16 * 5 * 5, 120),
                nn.ReLU(),
                nn.Linear(120, 84),
                nn.ReLU(),
                nn.Linear(84, 10)
                )
input = Variable(torch.randn(1, 3, 32, 32))
save_data_and_model("constant", input, model)


class Transpose(nn.Module):

    def __init__(self):
        super(Transpose, self).__init__()
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(x)
        return torch.t(x)


input = Variable(torch.randn(2, 3))
model = Transpose()
save_data_and_model("transpose", input, model)

input = Variable(torch.randn(1, 2, 3, 4))
pad = nn.ZeroPad2d((4,3, 2,1))  # left,right, top,bottom
save_data_and_model("padding", input, pad)


class DynamicReshapeNet(nn.Module):
    def __init__(self):
        super(DynamicReshapeNet, self).__init__()

    def forward(self, image):
        batch_size = image.size(0)
        channels = image.size(1)
        image = image.permute(0, 2, 3, 1).contiguous().view(batch_size, -1, channels)
        return image

input = Variable(torch.randn(1, 2, 3, 4))
model = DynamicReshapeNet()
save_data_and_model("dynamic_reshape", input, model)

input = Variable(torch.randn(1, 2, 3, 4))
resize = nn.Upsample(scale_factor=2, mode='nearest')
save_data_and_model("resize_nearest", input, resize)

input = Variable(torch.randn(1, 2, 3, 4))
resize = nn.Upsample(size=[6, 8], mode='bilinear')
save_data_and_model("resize_bilinear", input, resize)

if torch.__version__ == '1.4.0':
    input = Variable(torch.randn(1, 3, 4, 5))
    upsample_unfused = nn.Sequential(
            nn.Conv2d(3, 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(2),
            nn.Upsample(scale_factor=2, mode='nearest')
            )
    save_data_and_model("upsample_unfused_opset9_torch1.4", input, upsample_unfused)

    input = Variable(torch.randn(1, 3, 4, 5))
    resize_nearest_unfused = nn.Sequential(
            nn.Conv2d(3, 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(2),
            nn.Upsample(scale_factor=2, mode='nearest')
            )
    save_data_and_model("resize_nearest_unfused_opset11_torch1.4", input, resize_nearest_unfused, 11)

    input = Variable(torch.randn(1, 3, 4, 5))
    resize_bilinear_unfused = nn.Sequential(
            nn.Conv2d(3, 2, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(2),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            )
    save_data_and_model("resize_bilinear_unfused_opset11_torch1.4", input, resize_bilinear_unfused, 11)


if torch.__version__ == '1.2.0':
    input = Variable(torch.randn(1, 2, 3, 4))
    resize_nearest_unfused = nn.Sequential(
            nn.BatchNorm2d(2),
            nn.Upsample(scale_factor=2, mode='nearest')
            )
    save_data_and_model("upsample_unfused_torch1.2", input, resize_nearest_unfused)

class Unsqueeze(nn.Module):

    def __init__(self, dim):
        super(Unsqueeze, self).__init__()
        self.dim = dim

    def forward(self, x):
        return torch.unsqueeze(x, dim = self.dim)

input = Variable(torch.randn(1, 2, 3))
model = Unsqueeze(1)
model.eval()
save_data_and_model("unsqueeze", input, model)
save_data_and_model("unsqueeze_opset_13", input, model, version=13)

model = Unsqueeze(-2)
model.eval()
save_data_and_model("unsqueeze_neg_axes", input, model)

input = Variable(torch.randn(1, 2, 4, 5))
deconv_adjpad2d = nn.ConvTranspose2d(2, 3, (3, 2), stride=(1, 2), padding=(1, 2), output_padding=(0, 1))
save_data_and_model("deconv_adjpad_2d", input, deconv_adjpad2d)

input = Variable(torch.randn(1, 2, 3, 4, 5))
conv3d = nn.Conv3d(2, 3, (2, 3, 2), stride=(1, 1, 1), padding=(0, 0, 0), groups=1, dilation=(1, 1, 1), bias=False)
save_data_and_model("conv3d", input, conv3d)

input = Variable(torch.randn(1, 2, 3, 4, 5))
conv3d = nn.Conv3d(2, 3, (2, 3, 3), stride=(1, 2, 3), padding=(0, 1, 2), groups=1, dilation=(1, 2, 3), bias=True)
save_data_and_model("conv3d_bias", input, conv3d)

input = Variable(torch.randn(1, 8, 1, 10, 10))
conv3d = nn.Conv3d(8, 8, (1, 1, 1), stride=(1, 1, 1), padding=(1, 1, 1), groups=8, dilation=(1, 1, 1), bias=True)
save_data_and_model("conv3d_depthwise_bias", input, conv3d, export_params=True)

input = Variable(torch.randn(1, 16, 3, 16, 16))
conv3d = nn.Sequential(nn.Conv3d(16, 16, (3, 3, 3), padding=(1, 1, 1), groups=16, bias=True), nn.Sigmoid())
save_data_and_model("conv3d_depthwise_sigmoid", input, conv3d, export_params=True)

input = torch.randn(1, 2, 3, 4, 6)
maxpool3d = nn.MaxPool3d((3, 2, 5), stride=(2, 1, 2), padding=(1, 0, 2))
save_data_and_model("max_pool3d", input, maxpool3d)

input = torch.randn(1, 2, 3, 5, 6)
avepool3d = nn.AvgPool3d((3, 4, 3), stride=(1, 2, 3), padding=(1, 2, 0))
save_data_and_model("ave_pool3d", input, avepool3d)

input = Variable(torch.randn(1, 2, 3, 4, 5))
conv3d = nn.BatchNorm3d(2)
save_data_and_model("batch_norm_3d", input, conv3d)

class Softmax(nn.Module):

    def __init__(self):
        super(Softmax, self).__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        return self.softmax(x)

input = torch.randn(2, 3)
model = Softmax()
save_data_and_model("softmax", input, model)

class LogSoftmax(nn.Module):

    def __init__(self):
        super(LogSoftmax, self).__init__()
        self.log_softmax = nn.LogSoftmax(dim=-1)

    def forward(self, x):
        return self.log_softmax(x)

input = torch.randn(2, 3)
model = LogSoftmax()
save_data_and_model("log_softmax", input, model)

class Slice(nn.Module):

    def __init__(self, custom_slice=None):
        self.custom_slice=custom_slice
        super(Slice, self).__init__()

    def forward(self, x):
        if self.custom_slice:
           return x[self.custom_slice]

        return x[..., 1:-1, 0:3]

input = Variable(torch.randn(1, 2, 4, 4))
model = Slice()
save_data_and_model("slice", input, model)
save_data_and_model("slice_opset_11", input, model, version=11)

def generate_slice_neg_starts():
    x = np.random.randn(2, 3, 4, 3).astype(np.float32)
    y = x[-1:2, -3:-1, 2:3, 1:-1]

    starts = np.array([-1, -3, 2,  1], dtype=np.int64)
    starts = onnx.numpy_helper.from_array(starts, name='starts')
    ends =   np.array([ 2, -1, 3, -1], dtype=np.int64)
    ends =   onnx.numpy_helper.from_array(ends, name='ends')

    node = onnx.helper.make_node(
        'Slice',
        inputs=['X', 'starts', 'ends'],
        outputs=['Y'],
    )

    X = onnx.helper.make_tensor_value_info('X', onnx.TensorProto.FLOAT, list(x.shape))
    Y = onnx.helper.make_tensor_value_info('Y', onnx.TensorProto.FLOAT, list(y.shape))

    graph = onnx.helper.make_graph(
        [node],             # nodes
        'slice_neg_starts', # name
        [X],                # inputs
        [Y],                # outputs
    )

    graph.initializer.append(starts)
    graph.initializer.append(ends)

    model = onnx.helper.make_model(graph, producer_name='onnx')
    onnx.checker.check_model(model)

    name = 'slice_neg_starts'

    input_files = os.path.join("data", "input_" + name)
    np.save(input_files, x.data)

    output_files =  os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(y.data))

    models_files = os.path.join("models", name + ".onnx")
    onnx.save(model, models_files)

generate_slice_neg_starts()

def postprocess_model(model_path, inputs_shapes):
    onnx_model = onnx.load(model_path)

    def update_inputs_dims(model, input_dims):
        """
            This function updates the sizes of dimensions of the model's inputs to the values
            provided in input_dims. if the dim value provided is negative, a unique dim_param
            will be set for that dimension.
        """
        def update_dim(tensor, dim, i, j, dim_param_prefix):
            dim_proto = tensor.type.tensor_type.shape.dim[j]
            if isinstance(dim, int):
                if dim >= 0:
                    dim_proto.dim_value = dim
                else:
                    dim_proto.dim_param = dim_param_prefix + str(i) + '_' + str(j)
            elif isinstance(dim, str):
                dim_proto.dim_param = dim
            else:
                raise ValueError('Only int or str is accepted as dimension value, incorrect type: {}'.format(type(dim)))

        for i, input_dim_arr in enumerate(input_dims):
            for j, dim in enumerate(input_dim_arr):
                update_dim(model.graph.input[i], dim, i, j, 'in_')

        onnx.checker.check_model(model)
        return model

    onnx_model = update_inputs_dims(onnx_model, inputs_shapes)
    onnx.save(onnx_model, model_path)

input_2 = Variable(torch.randn(6, 6))
custom_slice_list = [
    slice(1, 3, 1),
    slice(0, 3, 2)
]
model_2 = Slice(custom_slice=custom_slice_list)
save_data_and_model("slice_opset_11_steps_2d", input_2, model_2, version=11)
postprocess_model("models/slice_opset_11_steps_2d.onnx", [['height', 'width']])

input_3 = Variable(torch.randn(3, 6, 6))
custom_slice_list_3 = [
    slice(None, None, 2),
    slice(None, None, 2),
    slice(None, None, 2)
]
model_3 = Slice(custom_slice=custom_slice_list_3)
save_data_and_model("slice_opset_11_steps_3d", input_3, model_3, version=11)
postprocess_model("models/slice_opset_11_steps_3d.onnx", [[3, 'height', 'width']])

input_4 = Variable(torch.randn(1, 3, 6, 6))
custom_slice_list_4 = [
    slice(0, 5, None),
    slice(None, None, None),
    slice(1, None, 2),
    slice(None, None, None)
]
model_4 = Slice(custom_slice=custom_slice_list_4)
save_data_and_model("slice_opset_11_steps_4d", input_4, model_4, version=11)
postprocess_model("models/slice_opset_11_steps_4d.onnx", [["batch_size", 3, 'height', 'width']])

input_5 = Variable(torch.randn(1, 2, 3, 6, 6))
custom_slice_list_5 = [
    slice(None, None, None),
    slice(None, None, None),
    slice(0, None, 3),
    slice(None, None, None),
    slice(None, None, 2)
]
model_5 = Slice(custom_slice=custom_slice_list_5)
save_data_and_model("slice_opset_11_steps_5d", input_5, model_5, version=11)

########### Slice with axes ###########
def generate_slice_with_axes():
    def generate_model(name, X, Y, starts, ends, axes, steps=None):
        starts = onnx.numpy_helper.from_array(starts, name='starts')
        ends = onnx.numpy_helper.from_array(ends, name='ends')
        axes = onnx.numpy_helper.from_array(axes, name='axes')
        inputs = ['X', 'starts', 'ends', 'axes']
        if steps is not None:
            steps = onnx.numpy_helper.from_array(steps, name='steps')
            inputs.append('steps')

        node = onnx.helper.make_node(
            'Slice',
            inputs,
            outputs=['Y'],
        )

        X = onnx.helper.make_tensor_value_info(
            'X', onnx.TensorProto.FLOAT, list(x.shape))
        Y = onnx.helper.make_tensor_value_info(
            'Y', onnx.TensorProto.FLOAT, list(y.shape))

        graph = onnx.helper.make_graph(
            [node],             # nodes
            name,               # name
            [X],                # inputs
            [Y],                # outputs
        )

        graph.initializer.append(starts)
        graph.initializer.append(ends)
        graph.initializer.append(axes)
        if steps is not None:
            graph.initializer.append(steps)

        model = onnx.helper.make_model(graph, producer_name='onnx')
        onnx.checker.check_model(model)

        input_files = os.path.join("data", "input_" + name)
        np.save(input_files, x.data)

        output_files = os.path.join("data", "output_" + name)
        np.save(output_files, np.ascontiguousarray(y.data))

        models_files = os.path.join("models", name + ".onnx")
        onnx.save(model, models_files)

    x = np.random.randn(20, 10, 5).astype(np.float32)
    starts = np.array([1, 2, 3], dtype=np.int64)
    ends = np.array([5, 11, 8], dtype=np.int64)
    axes = np.array([2, 0, 1], dtype=np.int64)
    y = x[2:11, 3:8, 1:5]
    generate_model("slice_nonseq_axes", x, y, starts, ends, axes)

    steps = np.array([1, 4, 2], dtype=np.int64)
    y = x[2:11:4, 3:8:2, 1:5:1]
    generate_model("slice_nonseq_axes_steps", x, y, starts, ends, axes, steps)

    starts = np.array([1, 2], dtype=np.int64)
    ends = np.array([5, 11], dtype=np.int64)
    axes = np.array([2, 0], dtype=np.int64)
    steps = np.array([1, 4], dtype=np.int64)
    y = x[2:11:4, :, 1:5:1]
    generate_model("slice_nonseq_miss_axes_steps", x, y, starts, ends, axes, steps)

    x = np.random.randn(3, 10, 8, 5).astype(np.float32)
    starts = np.array([0, 2, 3, 1], dtype=np.int64)
    ends = np.array([3, 9, 7, 4], dtype=np.int64)
    axes = np.array([-4, 1, -2, 3], dtype=np.int64)
    y = x[0:3, 2:9, 3:7, 1:4]
    generate_model("slice_neg_axes", x, y, starts, ends, axes)

    steps = np.array([1, 4, 3, 2], dtype=np.int64)
    y = x[0:3:1, 2:9:4, 3:7:3, 1:4:2]
    generate_model("slice_neg_axes_steps", x, y, starts, ends, axes, steps)

    starts = np.array([0, 3], dtype=np.int64)
    ends = np.array([3, 7], dtype=np.int64)
    axes = np.array([-4, -2], dtype=np.int64)
    steps = np.array([1, 3], dtype=np.int64)
    y = x[0:3:1, :, 3:7:3, :]
    generate_model("slice_neg_miss_axes_steps", x, y, starts, ends, axes, steps)

generate_slice_with_axes()


class Eltwise(nn.Module):

    def __init__(self):
        super(Eltwise, self).__init__()

    def forward(self, x):
        return x + 2.7 * x

input = Variable(torch.randn(1, 1, 2, 3, 4))
model = Eltwise()
save_data_and_model("eltwise3d", input, model)

class InstanceNorm(nn.Module):

    def __init__(self):
        super(InstanceNorm, self).__init__()
        self.inorm2 = nn.InstanceNorm2d(3, affine=True)

    def forward(self, x):
        x = self.inorm2(x)
        return x

input = Variable(torch.rand(1, 3, 4, 4))
model = InstanceNorm()
save_data_and_model("instancenorm", input, model)

class PoolConv(nn.Module):

    def __init__(self):
        super(PoolConv, self).__init__()
        self.pool = nn.MaxPool3d((3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))
        self.conv = nn.Conv3d(2, 2, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.pool(x)
        y = self.conv(x)
        return y

input = Variable(torch.randn(1, 2, 4, 4, 19))
model = PoolConv()
save_data_and_model("pool_conv_3d", input, model)

class DepthWiseAdd(nn.Module):

    def __init__(self):
        super(DepthWiseAdd, self).__init__()
        self.dconv1 = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=0, groups=8)
        self.dconv2 = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=0, groups=8)

    def forward(self, x):
        a = self.dconv1(x)
        b = self.dconv2(x)
        z = a + b
        z = z * 2
        return z


input = Variable(torch.randn(1, 8, 32, 32))
model = DepthWiseAdd()
model.eval()
save_data_and_model("depthwiseconv_add", input, model)

class DepthWiseStride2(nn.Module):

    def __init__(self):
        super(DepthWiseStride2, self).__init__()
        self.dconv1 = nn.Conv2d(8, 8, kernel_size=3, stride=2, padding=1, groups=8)

    def forward(self, x):
        a = self.dconv1(x)
        return a

input = Variable(torch.randn(1, 8, 6, 6))
model = DepthWiseStride2()
model.eval()
save_data_and_model("depthwise_stride2", input, model)

class Clip(nn.Module):

    def __init__(self):
        super(Clip, self).__init__()

    def forward(self, x):
        return torch.clamp(x, -0.1, 0.2)

model = Clip()
input = Variable(torch.rand(1, 10, 2, 2))
save_data_and_model('clip', input, model)

########### clip_init ###########

operation = "Clip"
min = -0.5
max = 0.5

input = np.random.randn(3, 4, 5).astype(np.float32)
output = np.clip(input, min, max)

X = onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [3, 4, 5])
MIN = onnx.helper.make_tensor_value_info('min', onnx.TensorProto.FLOAT, [1])
MAX = onnx.helper.make_tensor_value_info('max', onnx.TensorProto.FLOAT, [1])
Y = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [3, 4, 5])
MIN_INIT = onnx.helper.make_tensor("min", onnx.TensorProto.FLOAT, [1], np.array([min]))
MAX_INIT = onnx.helper.make_tensor("max", onnx.TensorProto.FLOAT, [1], np.array([max]))

name = "clip_init_min_max"
input = np.random.randn(3, 4, 5).astype(np.float32)
output = np.clip(input, min, max)

input_files = os.path.join("data", "input_" + name)
np.save(input_files, input.data)
output_files = os.path.join("data", "output_" + name)
np.save(output_files, np.ascontiguousarray(output.data))

node = onnx.helper.make_node(operation, inputs=['input', "min", "max"], outputs=['output'])
graph = onnx.helper.make_graph([node], name, [X, MIN, MAX], [Y], [MIN_INIT, MAX_INIT])
model = onnx.helper.make_model(graph, producer_name=name)
onnx.save(model, os.path.join("models", name + ".onnx"))

name = "clip_init_min"
input = np.random.randn(3, 4, 5).astype(np.float32)
output = np.clip(input, min, None)

input_files = os.path.join("data", "input_" + name)
np.save(input_files, input.data)
output_files = os.path.join("data", "output_" + name)
np.save(output_files, np.ascontiguousarray(output.data))

node = onnx.helper.make_node(operation, inputs=['input', "min", ""], outputs=['output'])
graph = onnx.helper.make_graph([node], name, [X, MIN], [Y], [MIN_INIT])
model = onnx.helper.make_model(graph, producer_name=name)
onnx.save(model, os.path.join("models", name + ".onnx"))

name = "clip_init_max"
input = np.random.randn(3, 4, 5).astype(np.float32)
output = np.clip(input, None, max)

input_files = os.path.join("data", "input_" + name)
np.save(input_files, input.data)
output_files = os.path.join("data", "output_" + name)
np.save(output_files, np.ascontiguousarray(output.data))

node = onnx.helper.make_node(operation, inputs=['input', "", "max"], outputs=['output'])
graph = onnx.helper.make_graph([node], name, [X, MAX], [Y], [MAX_INIT])
model = onnx.helper.make_model(graph, producer_name=name)
onnx.save(model, os.path.join("models", name + ".onnx"))

#################################

input = Variable(torch.randn(1, 3, 6, 6, 6))
deconv = nn.ConvTranspose3d(3, 3, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(0, 0, 0), bias=False)
save_data_and_model("deconv3d", input, deconv)

input = Variable(torch.randn(1, 3, 5, 4, 4))
deconv = nn.ConvTranspose3d(3, 5, kernel_size=(3, 3, 3), stride=(1, 1, 1), padding=(0, 0, 0), bias=True)
save_data_and_model("deconv3d_bias", input, deconv)

input = Variable(torch.randn(1, 3, 5, 5, 5))
deconv = nn.ConvTranspose3d(3, 2, kernel_size=(4, 3, 3), stride=(1, 1, 1), padding=(1, 0, 1), bias=True)
save_data_and_model("deconv3d_pad", input, deconv)

input = Variable(torch.randn(1, 3, 4, 5, 3))
deconv = nn.ConvTranspose3d(3, 5, kernel_size=(2, 3, 1), stride=(2, 2, 2), padding=(1, 2, 1), output_padding=1, bias=True)
save_data_and_model("deconv3d_adjpad", input, deconv)

input = np.random.rand(1, 3, 4, 2)
output = np.mean(input, axis=(2, 3), keepdims=True)
save_onnx_data_and_model(input, output, 'reduce_mean', 'ReduceMean', axes=(2, 3), keepdims=True)

input = np.random.rand(1, 3, 4, 2, 3)
output = np.mean(input, axis=(3, 4), keepdims=True)
save_onnx_data_and_model(input, output, 'reduce_mean3d', 'ReduceMean', axes=(3, 4), keepdims=True)

class Split(nn.Module):

    def __init__(self, *args, **kwargs):
        super(Split, self).__init__()
        self.split_size_sections = \
            kwargs.get('split_size_sections', 1)
        self.dim = kwargs.get('dim', 0)

    def forward(self, x):
        tup = torch.split(x, self.split_size_sections, self.dim)
        return torch.cat(tup)

class SimpleSplit(nn.Module):
    def forward(self, image):
        return torch.cat([img for img in image])


model = SimpleSplit()
input = torch.ones((1, 3, 2, 2))
save_data_and_model("split_0", input, model, version=11)

model = Split()
input = Variable(torch.tensor([1., 2.], dtype=torch.float32))
save_data_and_model("split_1", input, model)

model = Split(dim=0)
save_data_and_model("split_2", input, model)

model = Split(split_size_sections=[1, 1])
save_data_and_model("split_3", input, model)

model = Split(dim=0, split_size_sections=[1, 1])
save_data_and_model("split_4", input, model)

input2 = Variable(torch.tensor([1., 2., 3.], dtype=torch.float32))
model = Split(dim=0, split_size_sections=[1, 2])
save_data_and_model("split_5", input2, model, version=13)

model = Split(dim=-1, split_size_sections=[1, 2])
save_data_and_model("split_6", input2, model, version=13)



class SplitSizes(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SplitSizes, self).__init__()

    def forward(self, x):
        a, b, c, d = torch.split(x, [2, 3, 5, 10], 0)
        a = torch.mul(a, 2)
        b = torch.mul(b, 3)
        c = torch.mul(c, 5)
        d = torch.mul(d, 10)
        tup = (a, b, c, d)
        return torch.cat(tup)

model = SplitSizes()
input_ = Variable(torch.tensor(list(range(20)), dtype=torch.float32))
save_data_and_model("split_sizes", input_, model)

class SplitAxis(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SplitAxis, self).__init__()

    def forward(self, x):
        tup = torch.split(x, 2, -1)
        return torch.cat(tup, 1)

model = SplitAxis()
input_ = Variable(torch.randn(1, 10, dtype=torch.float32))
save_data_and_model("split_neg_axis", input_, model)

class SplitMax(nn.Module):

    def __init__(self):
        super(SplitMax, self).__init__()

    def forward(self, x):
        first, second = torch.split(x, (2, 4), dim=1)
        second, third = torch.split(second, (2, 2), dim=1)
        return torch.max(first, torch.max(second, third))

model = SplitMax()
input = Variable(torch.randn(1, 6, 2, 3))
save_data_and_model("split_max", input, model)

class Squeeze(nn.Module):

    def __init__(self):
        super(Squeeze, self).__init__()

    def forward(self, x):
        return torch.squeeze(x, dim=1)

input = Variable(torch.randn(3, 1, 2, 4))
model = Squeeze()
model.eval()
save_data_and_model("squeeze", input, model)
save_data_and_model("squeeze_axes_op13", input, model, version=13)

input = np.random.randn(1, 2, 1, 4).astype(np.float32)
output = np.squeeze(input)
save_onnx_data_and_model(input, output, "squeeze_no_axes", "Squeeze")

class Div(nn.Module):

    def __init__(self):
        super(Div, self).__init__()

    def forward(self, a, b):
        return torch.div(a, b)

a = Variable(torch.randn(1, 3, 2, 2))
b = Variable(torch.randn(1, 3, 2, 2))
model = Div()
model.eval()
save_data_and_model_multy_inputs("div", model, a, b)

class ReduceL2(nn.Module):

    def __init__(self):
        super(ReduceL2, self).__init__()

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=1, keepdim=True)
        l2norm = torch.div(x, norm)
        return l2norm.transpose(2, 3)

input = Variable(torch.randn(1, 3, 2, 4))
model = ReduceL2()
model.eval()
save_data_and_model("reduceL2", input, model)

class SoftMaxUnfused(nn.Module):

    def __init__(self):
        super(SoftMaxUnfused, self).__init__()

    def forward(self, x):
        exp = torch.exp(x)
        sum = torch.sum(exp, dim=2, keepdim=True)
        return exp / sum

input = Variable(torch.randn(1, 2, 4, 3))
model = SoftMaxUnfused()
save_data_and_model("softmax_unfused", input, model)

class FlattenByProd(nn.Module):
    def __init__(self):
        super(FlattenByProd, self).__init__()

    def forward(self, image):
        batch_size = image.size(0)
        channels = image.size(1)
        h = image.size(2)
        w = image.size(3)
        image = image.view(batch_size, channels*h*w)
        return image

input = Variable(torch.randn(1, 2, 3, 4))
model = FlattenByProd()
save_data_and_model("flatten_by_prod", input, model, version=11)

class ReshapeByDiv(nn.Module):
    def __init__(self):
        super(ReshapeByDiv, self).__init__()

    def forward(self, image):
        batch_size = image.size(0)
        channels = image.size(1)
        h = image.size(2)
        w = image.size(3)
        image = image.view(batch_size, channels*h*(w // 2), -1)
        return image

input = Variable(torch.randn(1, 2, 3, 4))
model = ReshapeByDiv()
save_data_and_model("dynamic_reshape_opset_11", input, model, version=11)

class Broadcast(nn.Module):

    def __init__(self):
        super(Broadcast, self).__init__()

    def forward(self, x, y):
        return x * y + (x - x) / y - y

input1 = Variable(torch.randn(1, 4, 1, 2))
input2 = Variable(torch.randn(1, 4, 1, 1))
save_data_and_model_multy_inputs("channel_broadcast", Broadcast(), input1, input2)

class FlattenConst(Function):
    @staticmethod
    def symbolic(g, x):
        return g.op("Flatten", x)

    @staticmethod
    def forward(self, x):
        return torch.flatten(x)

class FlattenModel(nn.Module):
    def __init__(self):
        super(FlattenModel, self).__init__()

    def forward(self, input):
        sizes = torch.tensor(input.shape)
        flatten = FlattenConst.apply(sizes)
        return input + flatten

x = Variable(torch.rand(1, 2))
model = FlattenModel()
save_data_and_model("flatten_const", x, model)

# Test ONNX Flatten with axis=rank (axis == number of input dimensions).
# In ONNX spec, axis range is [0, rank] inclusive. axis=rank means
# outer=product(all dims), inner=1, output shape=[total_elements, 1].
inp = np.random.rand(2, 3).astype(np.float32)
out = inp.reshape(6, 1)
np.save(os.path.join("data", "input_flatten_axis_numaxes.npy"), inp)
np.save(os.path.join("data", "output_flatten_axis_numaxes.npy"), out)
input_tensor = onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, [2, 3])
output_tensor = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, [6, 1])
flatten_node = onnx.helper.make_node('Flatten', inputs=['input'], outputs=['output'], axis=2)
graph = onnx.helper.make_graph([flatten_node], 'flatten_axis_numaxes', [input_tensor], [output_tensor])
flatten_axis_numaxes_model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid('', 11)])
flatten_axis_numaxes_model.ir_version = 6
onnx.checker.check_model(flatten_axis_numaxes_model)
onnx.save(flatten_axis_numaxes_model, os.path.join("models", "flatten_axis_numaxes.onnx"))

class Cast(nn.Module):
    def __init__(self):
        super(Cast, self).__init__()

    def forward(self, x):
        return x.type(torch.FloatTensor)

x = Variable(torch.randn(1, 2))
model = Cast()
save_data_and_model("cast", x, model)

class DynamicResize(nn.Module):
    def __init__(self):
        super(DynamicResize, self).__init__()

    def forward(self, x, y):
        h = y.size(2)
        w = y.size(3)
        up = nn.Upsample(size=[h, w], mode='bilinear')
        return up(x) + y

input_0 = Variable(torch.randn(1, 3, 8, 6))
input_1 = Variable(torch.randn(1, 3, 4, 3))
model = DynamicResize()
save_data_and_model_multy_inputs("dynamic_resize_9", model, input_0, input_1, version=9)
save_data_and_model_multy_inputs("dynamic_resize_10", model, input_0, input_1, version=10)
save_data_and_model_multy_inputs("dynamic_resize_11", model, input_0, input_1, version=11)
save_data_and_model_multy_inputs("dynamic_resize_13", model, input_0, input_1, version=13)

class DynamicResizeScale(nn.Module):
    def forward(self, x, y):
        up = nn.Upsample(scale_factor=(0.5, 0.5), mode='bilinear')
        return up(x) + y

input_0 = Variable(torch.randn(1, 3, 8, 6))
input_1 = Variable(torch.randn(1, 3, 4, 3))
model = DynamicResizeScale()
save_data_and_model_multy_inputs("dynamic_resize_scale_9", model, input_0, input_1, version=9, export_params=True)
save_data_and_model_multy_inputs("dynamic_resize_scale_10", model, input_0, input_1, version=10, export_params=True)
save_data_and_model_multy_inputs("dynamic_resize_scale_11", model, input_0, input_1, version=11, export_params=True)
save_data_and_model_multy_inputs("dynamic_resize_scale_13", model, input_0, input_1, version=13, export_params=True)

class Resize(nn.Module):
    def __init__(self, *args, **kwargs):
        super(Resize, self).__init__()

    def forward(self, x):
        return F.interpolate(input, [12, 12], mode="bilinear", align_corners=True)

input = Variable(torch.randn(1, 2, 6, 6))
model = Resize(input)
save_data_and_model("resize_size_opset11", input, model, 11)
save_data_and_model("resize_size_opset13", input, model, 13)

class ShapeConst(nn.Module):
    def __init__(self):
        super(ShapeConst, self).__init__()

    def forward(self, x):
      x = 2 * x
      z = torch.zeros(x.shape, dtype=torch.float32)
      return z + x

x = Variable(torch.Tensor([[1, 2, 3], [1, 2, 3]]))
model = ShapeConst()
save_data_and_model("shape_of_constant", x, model, version=11)


class LSTM(nn.Module):

    def __init__(self, features, hidden, batch, num_layers=1, bidirectional=False):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(features, hidden, num_layers, bidirectional=bidirectional)
        self.h0 = torch.zeros(num_layers + int(bidirectional), batch, hidden)
        self.c0 = torch.zeros(num_layers + int(bidirectional), batch, hidden)

    def forward(self, x):
        return self.lstm(x, (self.h0, self.c0))[0]

batch = 5
features = 4
hidden = 3
seq_len = 2

input = Variable(torch.randn(seq_len, batch, features))
lstm = LSTM(features, hidden, batch, bidirectional=False)
save_data_and_model("lstm", input, lstm)

input = Variable(torch.randn(seq_len, batch, features))
lstm = LSTM(features, hidden, batch, bidirectional=True)
save_data_and_model("lstm_bidirectional", input, lstm)

class LSTM_hidden_state_inputs(nn.Module):

    def __init__(self, features, hidden, batch, num_layers=1, bidirectional=False):
        super(LSTM_hidden_state_inputs, self).__init__()
        self.lstm = nn.LSTM(features, hidden, num_layers, bidirectional=bidirectional)

    def forward(self, x, h, c):
        return self.lstm(x, (h, c))[0]

batch = 1
features = 16
hidden = 8
seq_len = 2
num_layers = 1
bidirectional = False

lstm = LSTM_hidden_state_inputs(
    features,
    hidden,
    batch,
    num_layers=num_layers,
    bidirectional=bidirectional
)
input = torch.randn(seq_len, batch, features)
h0 = torch.randn(num_layers + int(bidirectional), batch, hidden)
c0 = torch.randn(num_layers + int(bidirectional), batch, hidden)
save_data_and_model_multy_inputs("lstm_init_h0_c0", lstm, input, h0, c0, export_params=True)

class HiddenLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=1, is_bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bi_coeff = 2 if is_bidirectional else 1
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, bidirectional=is_bidirectional)

    def forward(self, t):
        h_0 = torch.ones(self.num_layers * self.bi_coeff, t.size(1),
                         self.hidden_size)
        c_0 = torch.ones(self.num_layers * self.bi_coeff, t.size(1),
                         self.hidden_size)
        return self.lstm(t, (h_0, c_0))[0]

input = torch.randn(seq_len, batch, features)
hidden_lstm = HiddenLSTM(features, hidden, num_layers=3, is_bidirectional=False)
save_data_and_model("hidden_lstm", input, hidden_lstm, version=11, export_params=True)

input = torch.randn(seq_len, batch, features)
hidden_lstm = HiddenLSTM(features, hidden, num_layers=3, is_bidirectional=True)
save_data_and_model("hidden_lstm_bi", input, hidden_lstm, version=11, export_params=True)


class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2, is_bidirectional=False):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bi_coeff = 2 if is_bidirectional else 1
        self.gru = nn.GRU(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, bidirectional=is_bidirectional)

    def forward(self, t):
        h_0 = torch.ones(self.num_layers * self.bi_coeff, t.size(1),
                         self.hidden_size)
        return self.gru(t, h_0)[0]

input = torch.randn(seq_len, batch, features)
hidden_lstm = GRU(features, hidden, num_layers=3, is_bidirectional=False)
save_data_and_model("gru", input, hidden_lstm, version=11, export_params=True)

input = torch.randn(seq_len, batch, features)
hidden_lstm = GRU(features, hidden, num_layers=3, is_bidirectional=True)
save_data_and_model("gru_bi", input, hidden_lstm, version=11, export_params=True)


batch = 5
features = 4
hidden = 3
seq_len = 2
num_layers=1
bidirectional=True

class LSTM(nn.Module):

    def __init__(self, features, hidden, batch, num_layers, bidirectional):
        super(LSTM, self).__init__()
        self.lstm = nn.LSTM(features, hidden, num_layers, bidirectional=bidirectional)
        self.h0 = torch.from_numpy(np.ones((num_layers + int(bidirectional), batch, hidden), dtype=np.float32))
        self.c0 = torch.from_numpy(np.ones((num_layers + int(bidirectional), batch, hidden), dtype=np.float32))

    def forward(self, x):
        a, (b, c) = self.lstm(x, (self.h0, self.c0))
        if bidirectional:
            return torch.cat((a, b, c), dim=2)
        else:
            return torch.cat((a, b, c), dim=0)


input_ = Variable(torch.randn(seq_len, batch, features))
lstm = LSTM(features, hidden, batch, num_layers, bidirectional)
save_data_and_model("lstm_cell_bidirectional", input_, lstm, export_params=True)

bidirectional = False
input_ = Variable(torch.randn(seq_len, batch, features))
lstm = LSTM(features, hidden, batch, num_layers, bidirectional)
save_data_and_model("lstm_cell_forward", input_, lstm, export_params=True)


## Test for various sequence lengths and batch sizes
tup_bs_sl = [(1, 50), (50, 1), (5, 5)]
features = 4
hidden = 3
num_layers = 1
bidirectional = False

for sl, bs in tup_bs_sl:
    input_ = Variable(torch.randn(sl, bs, features))
    lstm = LSTM(features, hidden, bs, num_layers, bidirectional)
    gru  = GRU(features, hidden, num_layers, bidirectional)
    save_data_and_model(f"lstm_cell_batchsize_{bs}_seqlen_{sl}", input_, lstm, export_params=True)
    save_data_and_model(f"gru_cell_batchsize_{bs}_seqlen_{sl}", input_, lstm, export_params=True)

class Einsum(nn.Module):
    def __init__(self, equation):
        super(Einsum, self).__init__()
        self.equation = equation

    def forward(self, one, two):
        return torch.einsum(self.equation, one, two)

class EinsumSingleInput(Einsum):
    def forward(self, x):
        return torch.einsum(self.equation, x)

# inner/dot product
mat1 = torch.ones(4)
mat2 = torch.ones(4)
equation  = 'i,i'
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_inner", einsum, mat1, mat2, export_params=True)

# 1d hadamard
mat1 = torch.ones(4)
mat2 = torch.ones(4)
equation  = 'i,i->i'
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_hadamard", einsum, mat1, mat2, export_params=True)

# 2d test case
mat1 = torch.randn(4, 5)
mat2 = torch.randn(5, 8)
equation  = 'ij,jk->ik'
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_2d", einsum, mat1, mat2, export_params=True)

# 2d test case with ellipses
mat1 = torch.randn(4, 5)
mat2 = torch.randn(5, 8)
equation  = "...ij, ...jk -> ...ik"
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_2d_ellipses", einsum, mat1, mat2, export_params=True)

# 3d test case
mat1 = torch.ones(2, 4, 5)
mat2 = torch.ones(2, 5, 8)
equation  = 'bij,bjk->bik'
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_3d", einsum, mat1, mat2, export_params=True)

# 4d test case
mat1 = torch.randn(1, 4, 7, 9)
mat2 = torch.randn(1, 5, 9, 8)
equation  = 'imkj,injs->imnks'
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_4d", einsum, mat1, mat2, export_params=True)

# 5d test case
mat1 = torch.randn(4, 2, 3, 4, 5)
mat2 = torch.randn(4, 2, 3, 5, 8)
equation  = 'bhijk,bhikc->bhijc'
einsum = Einsum(equation)
output = einsum(mat1, mat2)

save_data_and_model_multy_inputs("einsum_5d", einsum, mat1, mat2, export_params=True)

# sum
mat = torch.randn(3, 4)
equation  =  "ij->i"
einsum = EinsumSingleInput(equation)
output = einsum(mat)

save_data_and_model("einsum_sum", mat, einsum, export_params=True)

# sum
mat = torch.randn(3, 5, 5)
equation  = "...ii ->...i"
einsum = EinsumSingleInput(equation)
output = einsum(mat)

save_data_and_model("einsum_batch_diagonal", mat, einsum, export_params=True)

# einsum transpose
mat = torch.randn(3, 4)
equation  = "ij->ji"
einsum = EinsumSingleInput(equation)
output = einsum(mat)

save_data_and_model("einsum_transpose", mat, einsum, export_params=True)


class TorchAttentionLayer(nn.Module):
    def __init__(self, embed_dim=6, num_heads=1):
        super(TorchAttentionLayer, self).__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            bias=True,
            batch_first=True)
    def forward(self, x):
        return self.attention(x, x, x)[0]

num_heads = 1
batch_size = 2
num_tokens = 5
emb_dim = 6
model = TorchAttentionLayer(embed_dim=emb_dim, num_heads=num_heads).eval()

x = torch.rand(batch_size, num_tokens, emb_dim)
with torch.no_grad():
    output = model(x)

save_data_and_model("pytorch_attention_single_head", x, model, export_params=True)
class Unflatten(torch.nn.Module):
    def __init__(self, E, times):
        super(Unflatten, self).__init__()
        self.E = E
        self.times = times

    def forward(self, x):
        return x.unflatten(-1, (self.times, self.E))

unflatten_dim = 5
times = 3
model = Unflatten(unflatten_dim, times).eval()

x = torch.rand(10, 3, unflatten_dim * times)
with torch.no_grad():
    output = model(x)

save_data_and_model("unflatten", x, model, export_params=True)

################# LSTM layout attribute #################
# ONNXRuntime refuses layout=1 (issue #26456), so the batch-first reference comes from the
# layout=0 twin (same weights) with only the spec's axis permutation applied:
#   X   (seq,batch,inp)      <-> (batch,seq,inp)
#   h/c (dirs,batch,hid)     <-> (batch,dirs,hid)
#   Y   (seq,dirs,batch,hid) <-> (batch,seq,dirs,hid)

def make_lstm_layout_model(layout, seq_length, batch_size, input_size, hidden_size,
                           num_directions, W, R, B, model_file):
    if layout == 0:
        x_shape = [seq_length, batch_size, input_size]
        h_shape = [num_directions, batch_size, hidden_size]
        y_shape = [seq_length, num_directions, batch_size, hidden_size]
        yh_shape = [num_directions, batch_size, hidden_size]
    else:
        x_shape = [batch_size, seq_length, input_size]
        h_shape = [batch_size, num_directions, hidden_size]
        y_shape = [batch_size, seq_length, num_directions, hidden_size]
        yh_shape = [batch_size, num_directions, hidden_size]

    lstm_node = onnx.helper.make_node(
        "LSTM",
        inputs=["x", "W", "R", "B", "", "hx", "cx"],
        outputs=["y", "y_h"],
        name="LSTM",
        layout=layout,
        hidden_size=hidden_size,
    )

    lstm_graph = onnx.helper.make_graph(
        [lstm_node],
        "layout_lstm",
        inputs=[onnx.helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                for name, shape in (("x", x_shape), ("hx", h_shape), ("cx", h_shape))],
        outputs=[onnx.helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
                 for name, shape in (("y", y_shape), ("y_h", yh_shape))],
        initializer=[onnx.helper.make_tensor(name, TensorProto.FLOAT, arr.shape, arr.flatten())
                     for name, arr in (("W", W), ("R", R), ("B", B))],
    )

    m = onnx.helper.make_model(lstm_graph,
                               producer_name="github.com/opencv/opencv_extra",
                               opset_imports=[onnx.helper.make_opsetid("", 16)])
    # keep the IR of the models this replaces: recent onnx defaults to an IR newer
    # than onnxruntime accepts, and the reference below needs ORT to load the model
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, model_file)


def gen_lstm_layout():
    import onnxruntime as ort

    input_size, hidden_size, batch_size, seq_length, num_directions = 3, 7, 5, 2, 1
    np.random.seed(0)

    # Non-trivial weights and inputs. With the all-ones data this test used to
    # carry every timestep is identical, so a wrong seq/batch ordering under
    # layout=1 produces the very same numbers and cannot be detected.
    W = np.random.randn(num_directions, 4 * hidden_size, input_size).astype(np.float32)
    R = np.random.randn(num_directions, 4 * hidden_size, hidden_size).astype(np.float32)
    B = np.random.randn(num_directions, 8 * hidden_size).astype(np.float32)

    x = np.random.randn(seq_length, batch_size, input_size).astype(np.float32)
    hx = np.random.randn(num_directions, batch_size, hidden_size).astype(np.float32)
    cx = np.random.randn(num_directions, batch_size, hidden_size).astype(np.float32)

    for layout in [0, 1]:
        basename = "lstm_layout_{}".format(layout)
        make_lstm_layout_model(layout, seq_length, batch_size, input_size, hidden_size,
                               num_directions, W, R, B,
                               os.path.join("models", basename + ".onnx"))

        # the reference always comes from the layout=0 twin
        session = ort.InferenceSession(os.path.join("models", "lstm_layout_0.onnx"))
        y, _y_h = session.run(None, {"x": x, "hx": hx, "cx": cx})

        if layout == 0:
            inputs = [x, hx, cx]
        else:
            inputs = [np.ascontiguousarray(a.transpose(1, 0, 2)) for a in (x, hx, cx)]
            y = np.ascontiguousarray(y.transpose(2, 0, 1, 3))

        for i, data in enumerate(inputs):
            np.save(os.path.join("data", "input_{}_{}.npy".format(basename, i)), data)
        # Net::forward("") returns the first graph output, i.e. Y
        np.save(os.path.join("data", "output_{}.npy".format(basename)), y)

gen_lstm_layout()


class MatMul(nn.Module):
    def __init__(self):
        super(MatMul, self).__init__()

    def forward(self, x):
      axis = len(x.shape)
      return x @ x.transpose(axis - 1, axis - 2)

model = MatMul()
x = Variable(torch.randn(2, 4))
save_data_and_model("matmul_2d", x, model)

x = Variable(torch.randn(3, 2, 4))
save_data_and_model("matmul_3d", x, model)

x = Variable(torch.randn(1, 3, 2, 4))
save_data_and_model("matmul_4d", x, model)

########### MatMul init ###########
def generate_matmul_init(name, inputA, inputB):
    output = inputA @ inputB
    shapeA = inputA.shape
    shapeB = inputB.shape
    shapeY = output.shape

    input_files = os.path.join("data", "input_" + name)
    np.save(input_files, inputA.data)
    output_files = os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(output.data))

    A = onnx.helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, shapeA)
    B = onnx.helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, shapeB)
    Y = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, shapeY)
    B_INIT = onnx.helper.make_tensor("B", onnx.TensorProto.FLOAT, shapeB, inputB)


    node = onnx.helper.make_node("MatMul", inputs=['A', "B",], outputs=['output'])
    graph = onnx.helper.make_graph([node], name, [A, B], [Y], [B_INIT])
    model = onnx.helper.make_model(graph, producer_name=name)
    onnx.save(model, os.path.join("models", name + ".onnx"))

inputA = np.random.randn(2, 3).astype(np.float32)
inputB = np.random.randn(3, 4).astype(np.float32)
generate_matmul_init("matmul_2d_init", inputA, inputB)

inputA = np.random.randn(5, 2, 3).astype(np.float32)
inputB = np.random.randn(5, 3, 4).astype(np.float32)
generate_matmul_init("matmul_3d_init", inputA, inputB)

inputA = np.random.randn(6, 2, 3, 4).astype(np.float32)
inputB = np.random.randn(6, 2, 4, 5).astype(np.float32)
generate_matmul_init("matmul_4d_init", inputA, inputB)

inputA = np.random.randn(2, 3, 4, 5).astype(np.float32)
inputB = np.random.randn(3, 5, 6).astype(np.float32)
generate_matmul_init("matmul_init_bcast", inputA, inputB)

def generate_matmul_init_2(name, inputA, inputB):
    outputY = inputA @ inputB
    shapeA = inputA.shape
    shapeB = inputB.shape
    shapeY = outputY.shape

    A = onnx.helper.make_tensor_value_info('A', onnx.TensorProto.FLOAT, shapeA)
    B = onnx.helper.make_tensor_value_info('B', onnx.TensorProto.FLOAT, shapeB)
    A_INIT = onnx.helper.make_tensor("A", onnx.TensorProto.FLOAT, shapeA, inputA)
    B_INIT = onnx.helper.make_tensor("B", onnx.TensorProto.FLOAT, shapeB, inputB)
    node1 = onnx.helper.make_node("MatMul", inputs=['A', "B",], outputs=['outputY'])

    input = outputY + np.random.rand()
    output = input + outputY
    shapeC = input.shape
    C = onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, shapeC)
    O = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, shapeY)
    node2 = onnx.helper.make_node("Add", inputs=['input', "outputY",], outputs=['output'])

    input_files = os.path.join("data", "input_" + name)
    np.save(input_files, input.data)
    output_files = os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(output.data))

    graph = onnx.helper.make_graph([node1, node2], name, [A, B, C], [O], [A_INIT, B_INIT])
    model = onnx.helper.make_model(graph, producer_name=name)
    onnx.save(model, os.path.join("models", name + ".onnx"))


inputA = np.random.randn(4, 5).astype(np.float32)
inputB = np.random.randn(5, 6).astype(np.float32)
generate_matmul_init_2("matmul_init_2", inputA, inputB)

x = np.random.rand(1, 3, 2)
output = np.mean(x, axis=1, keepdims=True)
save_onnx_data_and_model(x, output, 'reduce_mean_axis1', 'ReduceMean', axes=(1), keepdims=True)

x = np.random.rand(1, 3, 2)
output = np.mean(x, axis=2, keepdims=True)
save_onnx_data_and_model(x, output, 'reduce_mean_axis2', 'ReduceMean', axes=(2), keepdims=True)

class Expand(nn.Module):
    def __init__(self):
        super(Expand, self).__init__()

    def forward(self, x):
        return x.expand(1, 3, -1, -1, -1)

input = Variable(torch.randn(1, 3, 2, 4))
model = Expand()
model.eval()
save_data_and_model("expand", input, model, export_params=True, version=12)
simplify('models/expand.onnx', False)

class ExpandIdentity(nn.Module):
    def __init__(self):
        super(ExpandIdentity, self).__init__()

    def forward(self, x):
        return x.expand(1, 3, -1, -1)

input = Variable(torch.randn(1, 3, 2, 4))
model = ExpandIdentity()
model.eval()
save_data_and_model("expand_identity", input, model, export_params=True, version=12)
simplify('models/expand_identity.onnx', False)

class Expand(nn.Module):
    def __init__(self, shape):
        super(Expand, self).__init__()
        self.shape = shape

    def forward(self, x):
      return x.expand(self.shape)

x = Variable(torch.randn(1, 1, 2, 2))
model = Expand(shape=[2, 1, 2, 2])
save_data_and_model("expand_batch", x, model)

x = Variable(torch.randn(1, 1, 2, 2))
model = Expand(shape=[1, 3, 2, 2])
save_data_and_model("expand_channels", x, model)

x = Variable(torch.randn(1, 2, 1, 1))
model = Expand(shape=[1, 2, 3, 4])
save_data_and_model("expand_hw", x, model)

class NormL2(nn.Module):
    def __init__(self):
        super(NormL2, self).__init__()

    def forward(self, x):
      norm = torch.norm(x, p=2, dim=1, keepdim=True)
      clip = torch.clamp(norm, min=0)
      expand = clip.expand_as(x)
      return x / expand

model = NormL2()
x = Variable(torch.randn(1, 2, 3, 4))
save_data_and_model("reduceL2_subgraph", x, model)

model = nn.ZeroPad2d(1)
model.eval()
input = torch.rand(1, 3, 2, 4)
save_data_and_model("ZeroPad2d", input, model, version = 11)

model = nn.ReflectionPad2d(1)
model.eval()
input = torch.rand(1, 3, 2, 4)
save_data_and_model("ReflectionPad2d", input, model, version = 11)

# source: https://github.com/amdegroot/ssd.pytorch/blob/master/layers/modules/l2norm.py
class L2Norm(nn.Module):
    def __init__(self,n_channels, scale):
        super(L2Norm,self).__init__()
        self.n_channels = n_channels
        self.gamma = scale or None
        self.eps = 1e-10
        self.weight = nn.Parameter(torch.Tensor(self.n_channels))
        self.reset_parameters()

    def reset_parameters(self):
        init.constant_(self.weight,self.gamma)

    def forward(self, x):
        norm = x.pow(2).sum(dim=1, keepdim=True).sqrt()+self.eps
        #x /= norm
        x = torch.div(x,norm)
        out = self.weight.view(1, -1, 1, 1) * x
        return x

model = L2Norm(2, 20)
x = Variable(torch.randn(1, 2, 3, 4))
save_data_and_model("reduceL2_subgraph_2", x, model)

class reduceL2_subgraph2_2(nn.Module):
    def __init__(self):
        super(reduceL2_subgraph2_2, self).__init__()
        self.size = torch.Size([1, 3, 2, 4])

    def forward(self, x):
        norm = torch.norm(x, p=2, dim=1, keepdim=True)
        clip = torch.clamp(norm, min=0)
        expand = clip.expand([1, 3, 2, 4])
        return x / expand

input = Variable(torch.randn(1, 3, 2, 4))
model = reduceL2_subgraph2_2()
model.eval()
save_data_and_model("reduceL2_subgraph2_2", input, model, export_params=True, version=12)
simplify('models/reduceL2_subgraph2_2.onnx', False)

from torchvision.ops.misc import *
n = 3
model = FrozenBatchNorm2d(n)
model.eval()
input = Variable(torch.rand( 1, 3, 2, 4 ))
save_data_and_model("frozenBatchNorm2d", input, model)

class UpsampleUnfusedTwoInput(nn.Module):

    def __init__(self):
        super(UpsampleUnfusedTwoInput, self).__init__()
        self.conv1 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
        self.conv2 = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x, y):
        x = self.conv1(x)
        x = x.shape[-2:]
        y = self.conv2(y)
        y = F.interpolate(y, size=x, mode="nearest")
        return y

input_0 = Variable(torch.randn(1, 3, 4, 6))
input_1 = Variable(torch.randn(1, 3, 2, 2))
model = UpsampleUnfusedTwoInput()
save_data_and_model_multy_inputs("upsample_unfused_two_inputs_opset9_torch1.4", UpsampleUnfusedTwoInput(), input_0, input_1, version=9)
save_data_and_model_multy_inputs("upsample_unfused_two_inputs_opset11_torch1.4", UpsampleUnfusedTwoInput(), input_0, input_1, version=11)

class FrozenBatchNorm2d(nn.Module):
    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def forward(self, x):
        scale = self.weight * self.running_var.rsqrt()
        bias = self.bias - self.running_mean * scale
        scale = scale.reshape(1, -1, 1, 1)
        bias = bias.reshape(1, -1, 1, 1)
        return x * scale + bias

x = Variable(torch.randn(1, 2, 3, 4))
model = FrozenBatchNorm2d(2)
save_data_and_model("batch_norm_subgraph", x, model)

class GatherScalar(nn.Module):
    def forward(self, x):
        return x[1]

x = Variable(torch.randn(2))
model = GatherScalar()
save_data_and_model("gather_scalar", x, model)

class Gather(nn.Module):
    def forward(self, x):
        return x[..., 1]

x = Variable(torch.randn(2, 2, 2, 2))
model = Gather()
save_data_and_model("gather", x, model)

def create_range_test(name, np_dtype, onnx_dtype, start_val, end_val, step_val, inp, out):
    start = onnx.helper.make_node("Constant", inputs=[], outputs=["start1"], name="node-c1",
                    value=onnx.helper.make_tensor(name="c1v", data_type=onnx_dtype, dims=[], vals=np.asarray([start_val,], dtype=np_dtype)))
    end = onnx.helper.make_node("Constant", inputs=[], outputs=["end1"], name="node-c2",
                    value=onnx.helper.make_tensor(name="c2v", data_type=onnx_dtype, dims=[], vals=np.asarray([end_val,], dtype=np_dtype)))
    step = onnx.helper.make_node("Constant", inputs=[], outputs=["step1"], name="node-c3",
                    value=onnx.helper.make_tensor(name="c3v", data_type=onnx_dtype, dims=[], vals=np.asarray([step_val,], dtype=np_dtype)))

    range = onnx.helper.make_node("Range", inputs=["start1", "end1", "step1"], outputs=["range_output1"], name="node-r1")
    add = onnx.helper.make_node("Add", inputs=["input1", "range_output1"], outputs=["add_output1"], name="node-a1")

    graph = onnx.helper.make_graph([start, end, step, range, add], "graph123",
                        [onnx.helper.make_tensor_value_info("input1", onnx_dtype, [1, 4]),],
                        [onnx.helper.make_tensor_value_info("add_output1", onnx_dtype, [1, 4])])
    range_model = onnx.helper.make_model(graph, producer_name="model_range")
    onnx.checker.check_model(range_model)

    input_np = np.array(inp, dtype=np_dtype)
    output_np = np.array(out, dtype=np_dtype)

    onnx.save(range_model, os.path.join("models", name + ".onnx"))
    input_file = os.path.join("data", "input_" + name)
    np.save(input_file, input_np)
    output_file = os.path.join("data", "output_" + name)
    np.save(output_file, output_np)

create_range_test("range_float", np.float32, onnx.TensorProto.FLOAT, 1.1, 8.5, 2.0, [[0, 0, 0, 0]], [[1.1, 3.1, 5.1, 7.1]])
create_range_test("range_float_negative", np.float32, onnx.TensorProto.FLOAT, 8.5, 0.6, -2.0, [[0, 0, 0, 0]], [[8.5, 6.5, 4.5, 2.5]])

t = 1000000000
create_range_test("range_int32", np.int32, onnx.TensorProto.INT32, t + 1, t + 9, 2, [[0, 0, 0, 0]], [[t + 1, t + 3, t + 5, t + 7]])
create_range_test("range_int32_negative", np.int32, onnx.TensorProto.INT32, t + 8, t + 1, -2, [[0, 0, 0, 0]], [[t + 8, t + 6, t + 4, t + 2]])

t = 1000000000000000000
create_range_test("range_int64", np.int64, onnx.TensorProto.INT64, t + 1, t + 8, 2, [[0, 0, 0, 0]], [[t + 1, t + 3, t + 5, t + 7]])
create_range_test("range_int64_negative", np.int64, onnx.TensorProto.INT64, t + 9, t + 1, -2, [[0, 0, 0, 0]], [[t + 9, t + 7, t + 5, t + 3]])

class Conv(nn.Module):
    def forward(self, x, kernel):
        out = F.conv2d(x, kernel, groups=1)
        return out

x = Variable(torch.randn(2, 2, 10, 10))
kernel = Variable(torch.randn(2, 2, 2, 2))
model = Conv()
save_data_and_model_multy_inputs("conv_variable_w", model, x, kernel)

class ConvBias(nn.Module):
    def forward(self, x, kernel, bias):
      batch = kernel.size(0)
      channel = kernel.size(1)
      x = x.view(1, batch*channel, x.size(2), x.size(3))
      kernel = kernel.view(batch*channel, 1, kernel.size(2), kernel.size(3))
      conv = nn.Conv2d(batch*channel, batch*channel, kernel_size=(kernel.size(2), kernel.size(3)), bias=False, groups=batch*channel)
      conv.weight = nn.Parameter(kernel)
      conv.bias = nn.Parameter(bias)
      out = conv(x)
      out = out.view(batch, channel, out.size(2), out.size(3))
      return out

x = Variable(torch.randn(2, 2, 5, 5))
kernel = Variable(torch.randn(2, 2, 2, 2))
bias = Variable(torch.randn(4))
model = ConvBias()
save_data_and_model_multy_inputs("conv_variable_wb", model, x, kernel, bias)

x = Variable(torch.randn(1, 2, 2))
model = nn.Linear(2, 2, bias=True)
save_data_and_model("matmul_add", x, model)
input = np.random.rand(1, 3, 4, 2)
output = np.sum(input, axis=(-1), keepdims=False)
save_onnx_data_and_model(input, output, 'reduce_sum', 'ReduceSum', axes=(-1), keepdims=False)

x = Variable(torch.randn(1, 2, 2))
model = Expand(shape=[2, -1, -1, -1])
save_data_and_model("expand_neg_batch", x, model)

class LinearWithConstantInput(nn.Module):
    def __init__(self, in_dim = 2, const_dim=2, out_dim = 2):
        super(LinearWithConstantInput, self).__init__()
        self.in_dim = in_dim
        self.const_dim = const_dim
        self.lin_const = nn.Linear(const_dim, out_dim)
        self.lin_inp = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        x = x.reshape(-1, self.in_dim)
        const = torch.zeros(1, self.const_dim)
        x_projected = self.lin_inp(x)
        const_projected = self.lin_const(const)
        return x_projected*const_projected

x = Variable(torch.rand([1, 2, 2]))
model = LinearWithConstantInput()
save_data_and_model("lin_with_constant", x, model)

class MatmulWithTwoInputs(nn.Module):
    def __init__(self, in_dim = 2, const_dim=2, interm_dim = 2):
        super(MatmulWithTwoInputs, self).__init__()
        self.in_dim = in_dim
        self.const_dim = const_dim
        self.interm_dim = interm_dim
        self.linear_for_const = nn.Linear(const_dim, interm_dim)
        self.first_linear = nn.Linear(in_dim, interm_dim)
        self.second_linear = nn.Linear(interm_dim, 1)
    def forward(self, x):
        x = x.reshape(-1, self.in_dim)
        x_projected = self.first_linear(x)
        const = torch.zeros(1, self.interm_dim)
        const_projected = self.linear_for_const(const)
        const_projected = const_projected.expand(2, self.interm_dim)
        sum_tanh = torch.tanh(const_projected + x_projected)
        sum_tanh = sum_tanh.reshape(-1, self.interm_dim)
        sum_tanh_projected = self.second_linear(sum_tanh)
        sum_tanh_projected = sum_tanh_projected.reshape(1, 2)
        after_softmax = F.softmax(sum_tanh_projected, dim=1)
        return torch.matmul(after_softmax, x)

x = Variable(torch.rand([1, 2, 2]))
model = MatmulWithTwoInputs()
save_data_and_model("matmul_with_two_inputs", x, model)

class Power(nn.Module):
  def __init__(self, norm):
    super(Power, self).__init__()
    self.p = norm

  def forward(self, x):
    return x.pow(self.p)

x = Variable(torch.randn(2, 2))
model = Power(2)
save_data_and_model("pow2", x, model)

class Exp(nn.Module):
  def forward(self, x):
    return x.exp()

x = Variable(torch.randn(2, 2))
model = Exp()
save_data_and_model("exp", x, model)

class Ceil(nn.Module):
    def __init__(self):
        super(Ceil, self).__init__()

    def forward(self, x):
        return torch.ceil(x)

model = Ceil()
input = Variable(torch.randn(1, 2, 3, 4, dtype=torch.float32))
save_data_and_model("ceil", input, model, version = 11)

class Floor(nn.Module):
    def __init__(self):
        super(Floor, self).__init__()

    def forward(self, x):
        return torch.floor(x)

model = Floor()
input = Variable(torch.randn(1, 2, 3, 4, dtype=torch.float32))
save_data_and_model("floor", input, model, version = 11)

class Log(nn.Module):
    def __init__(self):
        super(Log, self).__init__()

    def forward(self, x):
        return torch.log(torch.abs(x + 0.1))

model = Log()
input = Variable(torch.randn(1, 2, 3, 4, dtype=torch.float32))
save_data_and_model("log", input, model, version = 11)

class Round(nn.Module):
    def __init__(self):
        super(Round, self).__init__()

    def forward(self, x):
        return torch.round(x)

model = Round()
input = Variable(torch.tensor([[-1.5, -1., -0.9, -0.5, -0.4, 0., 0.4, 0.5, 0.9, 1, 1.5]]))
save_data_and_model("round", input, model, version = 11)

class Sqrt(nn.Module):

    def __init__(self):
        super(Sqrt, self).__init__()

    def forward(self, a):
        return torch.sqrt(torch.FloatTensor.abs(a))

a = Variable(torch.randn(1, 3, 2, 2))
model = Sqrt()
save_data_and_model("sqrt", a, model)

class Equal(nn.Module):

    def __init__(self):
        super(Equal, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.conv(x)
        return (x == 0.5)*x

model = Equal()
input = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model("equal", input, model, version = 11, export_params=True)

class EqualSameDims(nn.Module):

    def __init__(self):
        super(EqualSameDims, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x1, x2):
        x1 = self.conv(x1)
        x2 = self.conv(x2)
        x1 = x1 == x2
        return x2*x1

model = EqualSameDims()
input1 = Variable(torch.rand(1, 3, 4, 5))
input2 = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model_multy_inputs("equal_same_dims", model, input1, input2, export_params=True)

class Less(nn.Module):

    def __init__(self):
        super(Less, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.conv(x)
        return (x < 0.7)*x

model = Less()
input = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model("less", input, model, version = 11, export_params=True)

class LessSameDims(nn.Module):

    def __init__(self):
        super(LessSameDims, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x1, x2):
        x1 = self.conv(x1)
        x2 = self.conv(x2)
        x1 = x1 < x2
        return x2*x1

model = LessSameDims()
input1 = Variable(torch.rand(1, 3, 4, 5))
input2 = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model_multy_inputs("less_same_dims", model, input1, input2, export_params=True)

class Greater(nn.Module):

    def __init__(self):
        super(Greater, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.conv(x)
        return (x > 0.5)*x

model = Greater()
input = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model("greater", input, model, version = 11, export_params=True)

class GreaterOrEqual(nn.Module):

    def __init__(self):
        super(GreaterOrEqual, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.conv(x)
        return (x >= 0.5)*x

model = GreaterOrEqual()
input = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model("greater_or_equal", input, model, version = 13, export_params=True)

class LessOrEqual(nn.Module):

    def __init__(self):
        super(LessOrEqual, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        x = self.conv(x)
        return (x <= 0.5)*x

model = LessOrEqual()
input = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model("less_or_equal", input, model, version = 13, export_params=True)

class GreaterSameDims(nn.Module):

    def __init__(self):
        super(GreaterSameDims, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)

    def forward(self, x1, x2):
        x1 = self.conv(x1)
        x2 = self.conv(x2)
        x1 = x1 > x2
        return x2*x1

model = GreaterSameDims()
input1 = Variable(torch.rand(1, 3, 4, 5))
input2 = Variable(torch.rand(1, 3, 4, 5))
save_data_and_model_multy_inputs("greater_same_dims", model, input1, input2, export_params=True)

class ReduceMaxGlobal(nn.Module):
  def forward(self, x):
    out = torch.max(x)
    return torch.unsqueeze(out, 0)

x = Variable(torch.randn(1, 3, 2, 2))
model = ReduceMaxGlobal()
save_data_and_model("reduce_max", x, model)

class ReduceMax(nn.Module):
    def __init__(self, axes):
        super(ReduceMax, self).__init__()
        self.axes = axes

    def forward(self, x):
        # torch.return_types.max(values, indices)
        out = torch.max(x, dim=self.axes, keepdim=False)[0]
        return out

x = Variable(torch.randn(1, 3, 2, 2))

model = ReduceMax(axes=0)
save_data_and_model("reduce_max_axis_0", x, model)

model = ReduceMax(axes=1)
save_data_and_model("reduce_max_axis_1", x, model)

class Min(nn.Module):
    def __init__(self, *args, **kwargs):
        super(Min, self).__init__()

    def forward(self, a, b):
        return torch.min(a, b)

model = Min()
input_0 = Variable(torch.randn(2, 3, 4, 5, dtype=torch.float32))
input_1 = Variable(torch.randn(2, 3, 4, 5, dtype=torch.float32))
save_data_and_model_multy_inputs("min", model, input_0, input_1, export_params=True)
simplify('models/min.onnx', False)

class ResizeConv(nn.Module):
    def __init__(
            self,
            in_channels,
            skip_channels,
            out_channels,
            use_batchnorm=True,
            attention_type=None,
    ):
        super().__init__()
        self.conv1 = conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=2,
            bias=False)

    def forward(self, x, skip=None):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.conv1(x)
        return x

x = Variable(torch.rand(1, 2, 2, 2))
model = ResizeConv(2, 0, 2)
save_data_and_model("resize_opset11_torch1.6", x, model, 11)

class Scale(nn.Module):
  def forward(self, x):
    w = torch.mean(x, axis=(2, 3), keepdim=True)
    return w * x

x = Variable(torch.randn(1, 3, 2, 2))
model = Scale()
save_data_and_model("scale", x, model)

class ScaleBroadcast(nn.Module):
    def __init__(self, *args, **kwargs):
        super(ScaleBroadcast, self).__init__()

    def forward(self, x0, x1, x2):
        return torch.mul(torch.mul(x0, x1), x2)

model = ScaleBroadcast()
input_0 = Variable(torch.ones(2, 1, 4, 5, dtype=torch.float32))
input_1 = Variable(torch.ones(1, 4, 1, dtype=torch.float32))
input_2 = Variable(torch.ones(2, 1, 4, 1, dtype=torch.float32))
save_data_and_model_multy_inputs("scale_broadcast", model, input_0, input_1, input_2)

class ScaleBroadcastMid(nn.Module):
    def __init__(self, *args, **kwargs):
        super(ScaleBroadcastMid, self).__init__()

    def forward(self, x0, x1):
        return torch.mul(x0, x1)

model = ScaleBroadcastMid()
input_0 = Variable(torch.ones(2, 1, 4, dtype=torch.float32))
input_1 = Variable(torch.ones(2, 5, 4, dtype=torch.float32))
save_data_and_model_multy_inputs("scale_broadcast_mid", model, input_0, input_1)

x = Variable(torch.randn(1, 3, 25))
conv1d = nn.Conv1d(3, 2, kernel_size=3, padding=2, stride=2, dilation=2, bias=False)
save_data_and_model("conv1d", x, conv1d)

x = Variable(torch.randn(1, 3, 25))
conv1d = nn.Conv1d(3, 2, kernel_size=3, padding=0, stride=1, dilation=1, bias=True)
save_data_and_model("conv1d_bias", x, conv1d)

class Conv1d(nn.Module):
    def forward(self, x, kernel):
        out = F.conv1d(x, kernel, groups=1)
        return out

x = Variable(torch.randn(2, 2, 10))
kernel = Variable(torch.randn(2, 2, 2))
model = Conv1d()
save_data_and_model_multy_inputs("conv1d_variable_w", model, x, kernel)

class Conv1dBias(nn.Module):
    def forward(self, x, kernel, bias):
      batch = x.size(0)
      channel = x.size(1)
      x = x.view(1, batch*channel, x.size(2))
      kernel = kernel.view(batch*channel, 1, 2)
      conv = nn.Conv1d(4, 4, kernel_size=2, bias=False, groups=4)
      conv.weight = nn.Parameter(kernel)
      conv.bias = nn.Parameter(bias)
      out = conv(x)
      out = out.view(batch, channel, out.size(2))
      return out

x = Variable(torch.randn(2, 2, 5))
kernel = Variable(torch.randn(2, 2, 2))
bias = Variable(torch.randn(4))
model = Conv1dBias()
save_data_and_model_multy_inputs("conv1d_variable_wb", model, x, kernel, bias)

class GatherMultiOutput(nn.Module):
    def __init__(self, in_dim = 2):
        super(GatherMultiOutput, self).__init__()
        self.in_dim = in_dim
        self.lin_inp = nn.Linear(in_dim, 2, bias=False)
    def forward(self, x):
        x_projected = self.lin_inp(x).long()
        x_gather = x_projected[:,0,:]
        x_float1 = x_gather.float()
        x_float2 = x_gather.float()
        x_float3 = x_gather.float()
        return x_float1+x_float2+x_float3

x = Variable(torch.zeros([1, 2, 2]))
model = GatherMultiOutput()
save_data_and_model("gather_multi_output", x, model)


class UnsqueezeAndConv(nn.Module):
    def __init__(self):
        super(UnsqueezeAndConv, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        x = x.unsqueeze(axis=0)
        out = self.conv(x)
        return out

x = Variable(torch.randn(3, 10, 10))
model = UnsqueezeAndConv()
save_data_and_model("unsqueeze_and_conv_dynamic_axes", x, model)
postprocess_model("models/unsqueeze_and_conv_dynamic_axes.onnx", [[3, 'height', 'width']])

class SqueezeAndConv(nn.Module):
    def __init__(self):
        super(SqueezeAndConv, self).__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=1, stride=1, padding=0)
    def forward(self, x):
        x = x.squeeze()
        out = self.conv(x)
        return out

x = Variable(torch.randn(2, 1, 3, 3, 3))
model = SqueezeAndConv()
save_data_and_model("squeeze_and_conv_dynamic_axes", x, model)
postprocess_model("models/squeeze_and_conv_dynamic_axes.onnx", [["batch_size", 1, "channels", 'height', 'width']])

x = Variable(torch.randn(2))
model = GatherScalar()
save_data_and_model("gather_scalar_dynamic_axes", x, model)
postprocess_model("models/gather_scalar_dynamic_axes.onnx", [['shape']])

x = Variable(torch.randn(2, 2, 2, 2))
print(x)
model = Gather()
print(model(x))
print(model(x).shape)
save_data_and_model("gather_dynamic_axes", x, model)
postprocess_model("models/gather_dynamic_axes.onnx", [["batch_size", 2, 'height', 'width']])

input = Variable(torch.randn(1, 2, 4, 4))
model = Slice()
save_data_and_model("slice_dynamic_axes", input, model)
save_data_and_model("slice_opset_11_dynamic_axes", input, model, version=11)
postprocess_model("models/slice_dynamic_axes.onnx", [["batch_size", 2, 'height', 'width']])
postprocess_model("models/slice_opset_11_dynamic_axes.onnx", [["batch_size", 2, 'height', 'width']])

x = Variable(torch.rand(1, 2, 2, 2))
model = ResizeConv(2, 0, 2)
save_data_and_model("resize_opset11_torch1.6_dynamic_axes", x, model, 11)
postprocess_model("models/resize_opset11_torch1.6_dynamic_axes.onnx", [["batch_size", 2, 'height', 'width']])

maxpooling_sigmoid = nn.Sequential(
          nn.MaxPool2d(kernel_size=4, stride=2, padding=(1, 2), dilation=1),
          nn.Sigmoid()
        )
input = Variable(torch.randn(2, 3, 12, 18))
save_data_and_model("maxpooling_sigmoid_dynamic_axes", input, maxpooling_sigmoid)
postprocess_model("models/maxpooling_sigmoid_dynamic_axes.onnx", [[2, 3, 'height', 'width']])

ave_pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
input = Variable(torch.randn(1, 3, 7, 5))
save_data_and_model("average_pooling_dynamic_axes", input, ave_pool)
postprocess_model("models/average_pooling_dynamic_axes.onnx", [[1, 3, 'height', 'width']])

class DynamicBatch(nn.Module):
    def __init__(self, *args, **kwargs):
        super(DynamicBatch, self).__init__()
        self.pool = nn.MaxPool2d(2, stride=2)

    def forward(self, x):
        return torch.cat((self.pool(x), torch.ones(2, 3, 1, 2)))

model = DynamicBatch()
input_ = Variable(torch.ones(2, 3, 3, 4, dtype=torch.float32))
save_data_and_model("dynamic_batch", input_, model, export_params=True)
postprocess_model("models/dynamic_batch.onnx", [['batch_size', 3, 3, 4]])

x = Variable(torch.randn(1, 3, 10))
max_pool = nn.MaxPool1d(kernel_size=(5), stride=1, padding=2, dilation=1)
save_data_and_model("maxpooling_1d", x, max_pool)

x = Variable(torch.randn(2, 3, 12))
maxpooling_sigmoid = nn.Sequential(
          nn.MaxPool1d(kernel_size=4, stride=2, padding=(2), dilation=1),
          nn.Sigmoid()
        )
save_data_and_model("maxpooling_sigmoid_1d", x, maxpooling_sigmoid)

x = Variable(torch.randn(2, 3, 12))
maxpool2 = nn.Sequential(
           nn.MaxPool1d(kernel_size=5, stride=1, padding=0, dilation=1),
           nn.MaxPool1d(kernel_size=3, stride=1, padding=0, dilation=1)
           )
save_data_and_model("two_maxpooling_1d", x, maxpool2)

x = Variable(torch.randn(1, 3, 7))
ave_pool = nn.AvgPool1d(kernel_size=3, stride=2, padding=1)
save_data_and_model("average_pooling_1d", x, ave_pool)

class PoolConv1d(nn.Module):

    def __init__(self):
        super(PoolConv1d, self).__init__()
        self.pool = nn.MaxPool1d(3, stride=2, padding=1)
        self.conv = nn.Conv1d(2, 2, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.pool(x)
        y = self.conv(x)
        return y

x = Variable(torch.randn(1, 2, 4))
model = PoolConv1d()
save_data_and_model("pool_conv_1d", x, model)

class Conv1ResizePoold(nn.Module):
    def __init__(self):
        super(Conv1ResizePoold, self).__init__()
        self.pool = nn.MaxPool1d(3, stride=2, padding=1)
        self.conv = nn.Conv2d(2, 2, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        batch_size = x.size(0)
        channels = x.size(1)
        x = self.conv(x)
        x = x.view(batch_size, channels, -1)
        y = self.pool(x)
        return y

x = Variable(torch.randn(1, 2, 20, 20))
model = Conv1ResizePoold()
save_data_and_model("conv_resize_pool_1d", x, model)

class Mish(nn.Module):
    def forward(self, x):
        return x * (torch.tanh(F.softplus(x)))

x = Variable(torch.randn([1, 2, 2, 2]))
model = Mish()
save_data_and_model("mish", x, model)

class Mish2(nn.Module):
    def forward(self, x):
        return x * (torch.tanh(torch.log(torch.exp(x) + 1)))

x = Variable(torch.randn([1, 2, 2, 2]))
model = Mish2()
save_data_and_model("mish_no_softplus", x, model)

class PadCalculation(nn.Module):
    def forward(self, x):
        y = F.max_pool2d(x, kernel_size=2)
        diff_h = x.shape[2] - y.shape[2]
        diff_w = x.shape[3] - y.shape[3]
        y = F.pad(y, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2])
        return y

x = Variable(torch.randn([1, 1, 3, 4]))
model = PadCalculation()
save_data_and_model("calc_pads", x, model, version=11)

class NormalizeFusion(nn.Module):
    def forward(self, x):
        mul = x * x
        sum = torch.sum(mul, dim=(1), keepdim=True)
        maximum = torch.clamp(sum, min=1e-8)
        sqrt = torch.sqrt(maximum)
        reciprocal = torch.reciprocal(sqrt)
        return x * reciprocal

x = Variable(torch.randn([2, 3]))
model = NormalizeFusion()
save_data_and_model("normalize_fusion", x, model)

class CumSum(nn.Module):
    def __init__(self, dim):
        super(CumSum, self).__init__()
        self._dim = dim

    def forward(self, x):
        return torch.cumsum(x, self._dim, dtype=x.dtype)

x = torch.randn(2, 3)
save_data_and_model("cumsum_2d_dim_1", x, CumSum(dim=1), version=11)

x = torch.randn(2, 3, 4)
save_data_and_model("cumsum_3d_dim_2", x, CumSum(dim=2), version=11)

x = torch.randint(100, 200, (3, 4, 5), dtype=torch.int32)
save_data_and_model("cumsum_3d_dim_2_int32", x, CumSum(dim=2), version=18)

x = torch.randint(1000000000000000, 1000000000000200, (4, 3, 2), dtype=torch.int64)
save_data_and_model("cumsum_3d_dim_2_int64", x, CumSum(dim=2), version=18)

# test: CumSum exclusive layer should not be executed inplace
dims = h.make_node("Constant", inputs=[], outputs=["dims1"], name="node-c1",
                   value=h.make_tensor(name="c1v", data_type=onnx.TensorProto.INT64, dims=[], vals=np.asarray([1, ], dtype=np.int64)))
one = h.make_node("Constant", inputs=[], outputs=["one1"], name="node-c2",
                   value=h.make_tensor(name="c2v", data_type=onnx.TensorProto.FLOAT, dims=[], vals=np.asarray([1, ], dtype=np.float32)))

mult = h.make_node("Mul", inputs=["input1", "one1"], outputs=["mul_output1"], name="node-m1")
cumsum = h.make_node("CumSum", inputs=["mul_output1", "dims1"], outputs=["cumsum_output1"], name="node-r1", exclusive=1)

graph = h.make_graph([dims, one, mult, cumsum], "graph123",
                     [h.make_tensor_value_info("input1", onnx.TensorProto.FLOAT, [1, 3, 1, 1]),],
                     [h.make_tensor_value_info("cumsum_output1", onnx.TensorProto.FLOAT, [1, 3, 1, 1])])
cumsum_model = h.make_model(graph, producer_name="model_cumsum")
onnx.checker.check_model(cumsum_model)

input_np = np.array([1, 2, 3], dtype=np.float32).reshape(1, 3, 1, 1)
output_np = np.array([0, 1, 3], dtype=np.float32).reshape(1, 3, 1, 1)
save_data_and_onnx_model("cumsum_exclusive_inplace", input_np, output_np, cumsum_model)

# where layer
class Where(nn.Module):
    def __init__(self, *args, **kwargs):
        super(Where, self).__init__()

    def forward(self, x):
        a = torch.ones((6,6))
        b = torch.zeros((2, 6, 6))

        return torch.where(x > 0, a, b)

input = Variable(torch.randn(1, 2, 6, 6))
model = Where(input)
save_data_and_model("where_layer", input, model, 13)

# tf2onnx models
def save_data_and_tf_function(tf_function, name, input):
    input = input.astype(np.float32)
    np.save(os.path.join("data", "input_" + name + ".npy"), input)
    output = tf_function(input)
    np.save(os.path.join("data", "output_" + name + ".npy"), output)
    cumsum_model = tf2onnx.convert.from_function(
        function=tf_function,
        input_signature=[tf.TensorSpec(input.shape, tf.float32)],
        opset=14)[0]
    onnx.save(cumsum_model, os.path.join("models", name + ".onnx"))

x = np.random.rand(3)

@tf.function
def cumsum_exclusive_1d(x):
    return tf.cumsum(x, exclusive=True, reverse=False)

save_data_and_tf_function(cumsum_exclusive_1d, "cumsum_1d_exclusive_1", x)

@tf.function
def cumsum_reverse(x):
    return tf.cumsum(x, exclusive=False, reverse=True)

save_data_and_tf_function(cumsum_reverse, "cumsum_1d_reverse", x)

@tf.function
def cumsum_exclusive_1d_reverse(x):
    return tf.cumsum(x, exclusive=True, reverse=True)

save_data_and_tf_function(cumsum_exclusive_1d_reverse, "cumsum_1d_exclusive_1_reverse", x)

x = np.random.rand(1, 2, 3, 4)

@tf.function
def Not(x):
    return tf.cast(tf.math.logical_not(tf.math.less(x, 0.5)), tf.float32)

save_data_and_tf_function(Not, "not", x)

#paddle2onnx model
class Resize_HumanSeg(paddle.nn.Layer):
    def __init__(self, ):
        super(Resize_HumanSeg, self).__init__()

    def forward(self, x0):
        x1 = paddle.nn.functional.interpolate(x0,size=[6,8],mode='bilinear',align_corners=False)
        return x1

def save_data_and_paddle_model(model, name, input_data):
    model.eval()
    np.save(os.path.join("data", "input_" + name + ".npy"), input_data.numpy())
    output = model(input_data)
    np.save(os.path.join("data", "output_" + name + ".npy"), output.numpy())
    inputs = [paddle.static.InputSpec(shape=input_data.shape, dtype="float32")]
    paddle.onnx.export(model, "models/" + name,
                       input_spec=inputs,
                       opset_version=11)

input_shape = [1, 2, 3, 4]
x = paddle.rand(input_shape, dtype="float32")
save_data_and_paddle_model(Resize_HumanSeg(), "resize_humanseg", x)

class SubFromConstBroadcast(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SubFromConstBroadcast, self).__init__()
        self.const = torch.randn(1, 3, dtype=torch.float32)

    def forward(self, x):
        return self.const - x

model = SubFromConstBroadcast()
input_ = Variable(torch.randn(2, 3, dtype=torch.float32))
save_data_and_model("sub_from_const_broadcast", input_, model)

class SubFromConstEltWise(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SubFromConstEltWise, self).__init__()
        self.const = torch.randn(1, 2, 3, 4, dtype=torch.float32)

    def forward(self, x):
        return self.const - x

model = SubFromConstEltWise()
input_ = Variable(torch.randn(1, 2, 3, 4, dtype=torch.float32))
save_data_and_model("sub_from_const_eltwise", input_, model)

class SubFromConst1(nn.Module):
    def __init__(self, *args, **kwargs):
        super(SubFromConst1, self).__init__()

    def forward(self, x):
        return 1 - x

model = SubFromConst1()
input_ = Variable(torch.randn(1, 2, 3, 4, dtype=torch.float32))
save_data_and_model("sub_from_const1", input_, model)

class ArgMax(nn.Module):
    def __init__(self, *args, **kwargs):
        super(ArgMax, self).__init__()

    def forward(self, x):
        return torch.argmax(x, dim=2, keepdims=False)

model = ArgMax()
input_ = Variable(torch.randn(2, 3, 4, 5, dtype=torch.float32))
save_data_and_model("argmax", input_, model)

class ArgMin(nn.Module):
    def __init__(self, *args, **kwargs):
        super(ArgMin, self).__init__()

    def forward(self, x):
        return torch.argmin(x, dim=-1, keepdims=True)

model = ArgMin()
input_ = Variable(torch.randn(2, 3, 4, 5, dtype=torch.float32))
save_data_and_model("argmin", input_, model)

########################## const / x ##########################

node = onnx.helper.make_node('Div', inputs=['x', 'y'], outputs=['z'])

x = np.array([2]).astype(np.float32)
y = np.array([[4, 4], [4, 4]]).astype(np.float32)
name = 'div_const'
input_files = os.path.join("data", "input_" + name)
np.save(input_files, x.data)
np.save(input_files, y.data)

z = (x / y).astype(np.float32)
output_files =  os.path.join("data", "output_" + name)
np.save(output_files, np.ascontiguousarray(z.data))

X = onnx.helper.make_tensor('x', onnx.TensorProto.FLOAT, x.shape, x)
Y = onnx.helper.make_tensor_value_info('y', onnx.TensorProto.FLOAT, y.shape)
Z = onnx.helper.make_tensor_value_info('z', onnx.TensorProto.FLOAT, z.shape)

graph = onnx.helper.make_graph([node], 'div_const', [Y], [Z], initializer=[X])
model = onnx.helper.make_model(graph, producer_name=name)
models_files = os.path.join("models", name + ".onnx")
onnx.save(model, models_files)

########################## const / x ##########################

class OutputRegistration(nn.Module):
    def __init__(self):
        super(OutputRegistration, self).__init__()
        self.c = torch.randn(2, 2)

    def forward(self, a, b):
        return (a + b) + self.c

a = Variable(torch.randn(2, 2))
b = Variable(torch.randn(2, 2))
model = OutputRegistration()
save_data_and_model_multy_inputs('output_registration', model, a, b)
model = onnx.load('models/output_registration.onnx')
model.graph.node[0].name = model.graph.output[0].name
onnx.save(model, 'models/output_registration.onnx')

# ########################## GEMM ##########################
# The original code is : https://github.com/onnx/onnx/blob/main/onnx/backend/test/case/node/gemm.py
def gemm_reference_implementation(A: np.ndarray, B: np.ndarray, C: Optional[np.ndarray] = None, alpha: float = 1., beta: float = 1., transA: int = 0,
                                  transB: int = 0) -> np.ndarray:
    A = A if transA == 0 else A.T
    B = B if transB == 0 else B.T
    C = C if C is not None else np.array(0)

    Y = alpha * np.dot(A, B) + beta * C

    return Y

## gemm without transB
input_np = np.random.rand(2, 10).astype("float32")
inputs = [onnx.helper.make_tensor_value_info("input1", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[input_np.dtype], shape=input_np.shape)]

weight_np = np.random.rand(10, 3).astype("float32")
weight_tensor = onnx.helper.make_tensor('weight_tensor', data_type=onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[weight_np.dtype], dims=weight_np.shape, vals=weight_np)

outputs = [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, shape=(2, 3))]

nodes = [onnx.helper.make_node("Gemm", ["input1", "weight_tensor"], ["output"])]

graph = onnx.helper.make_graph(nodes,
                            "gemm_test",
                            inputs,
                            outputs, initializer=[weight_tensor])
gemm_model = onnx.helper.make_model(graph)
output_np = gemm_reference_implementation(input_np, weight_np)
save_data_and_onnx_model("gemm_no_transB", input_np, output_np, gemm_model)

## gemm with transB = 0

nodes2 = [onnx.helper.make_node("Gemm", ["input1", "weight_tensor"], ["output"], transB=0)]
graph2 = onnx.helper.make_graph(nodes2,
                            "gemm_test",
                            inputs,
                            outputs, initializer=[weight_tensor])
gemm_model2 = onnx.helper.make_model(graph2)
output_np = gemm_reference_implementation(input_np, weight_np)
save_data_and_onnx_model("gemm_transB_0", input_np, output_np, gemm_model2)

## gemm with transA = 1, transB = 1 and the first input is constance.

weight_np = np.random.rand(10, 2).astype("float32")
weight_tensor = helper.make_tensor('weight_tensor', data_type=onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[weight_np.dtype], dims=weight_np.shape, vals=weight_np)

input_np = np.random.rand(3, 10).astype("float32")
inputs = [helper.make_tensor_value_info("input1", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[input_np.dtype], shape=input_np.shape)]

outputs = [helper.make_tensor_value_info("output", TensorProto.FLOAT, shape=(2, 3))]

nodes = [helper.make_node("Gemm", ["weight_tensor", "input1"], ["output"], transA=1, transB=1)]

graph = helper.make_graph(nodes,
                            "gemm_test",
                            inputs,
                            outputs, initializer=[weight_tensor])
gemm_model = helper.make_model(graph)
output_np = gemm_reference_implementation(weight_np.T, input_np.T)
save_data_and_model("gemm_first_const", input_np, output_np, gemm_model)

## gemm with bias

def generate_gemm_bias(name, inputA, inputB, inputC):
    outputY = gemm_reference_implementation(inputA, inputB, inputC)

    A = onnx.helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, inputA.shape)
    B = onnx.helper.make_tensor_value_info("B", onnx.TensorProto.FLOAT, inputB.shape)
    C = onnx.helper.make_tensor_value_info("C", onnx.TensorProto.FLOAT, inputC.shape)
    B_INIT = onnx.helper.make_tensor("B", onnx.TensorProto.FLOAT, inputB.shape, inputB)
    C_INIT = onnx.helper.make_tensor("C", onnx.TensorProto.FLOAT, inputC.shape, inputC)
    Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, outputY.shape)
    node = onnx.helper.make_node("Gemm", inputs=["A", "B", "C"], outputs=["Y"])
    graph = onnx.helper.make_graph([node], name, [A, B, C], [Y], [B_INIT, C_INIT])
    model = onnx.helper.make_model(graph, producer_name=name)
    onnx.save(model, os.path.join("models", name + ".onnx"))

    input_files = os.path.join("data", "input_" + name)
    np.save(input_files, inputA.data)
    output_files = os.path.join("data", "output_" + name)
    np.save(output_files, np.ascontiguousarray(outputY.data))

inputA = np.random.ranf([3, 6]).astype(np.float32)
inputB = np.random.ranf([6, 4]).astype(np.float32)
inputC = np.random.ranf([1, 4]).astype(np.float32)
generate_gemm_bias("gemm_vector_bias", inputA, inputB, inputC)

## gemm with dynamic inputs

def save_tensor_as_pb(tensor: np.ndarray, name: str, filepath: str):
    tensor_proto = numpy_helper.from_array(tensor, name=name)
    with open(filepath, 'wb') as f:
        f.write(tensor_proto.SerializeToString())


def generate_gemm_dynmaic_inputs(name, inputA, inputB, inputC, path_data, path_models):
    outputY = gemm_reference_implementation(inputA, inputB, inputC)

    A = onnx.helper.make_tensor_value_info("A", onnx.TensorProto.FLOAT, inputA.shape)
    B = onnx.helper.make_tensor_value_info("B", onnx.TensorProto.FLOAT, inputB.shape)
    C = onnx.helper.make_tensor_value_info("C", onnx.TensorProto.FLOAT, inputC.shape)
    Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, outputY.shape)
    node = onnx.helper.make_node("Gemm", inputs=["A", "B", "C"], outputs=["Y"])
    graph = onnx.helper.make_graph([node], name, [A, B, C], [Y])
    model = onnx.helper.make_model(graph, producer_name=name)
    onnx.save(model, os.path.join(path_models,  f"{name}.onnx"))

    save_tensor_as_pb(inputA, "A", os.path.join(path_data, f"input_{name}_0.pb"))
    save_tensor_as_pb(inputB, "B", os.path.join(path_data, f"input_{name}_1.pb"))
    save_tensor_as_pb(inputC, "C", os.path.join(path_data, f"input_{name}_2.pb"))
    save_tensor_as_pb(outputY, "Y", os.path.join(path_data, f"output_{name}.pb"))


gemm_dynamic_inputs_testcases = {
    "vector_bias" : {
        "inputA" : np.random.ranf([3, 6]).astype(np.float32),
        "inputB" : np.random.ranf([6, 4]).astype(np.float32),
        "inputC" : np.random.ranf([1, 4]).astype(np.float32),
    },
    "matrix_bias" : {
        "inputA" : np.random.ranf([3, 6]).astype(np.float32),
        "inputB" : np.random.ranf([6, 4]).astype(np.float32),
        "inputC" : np.random.ranf([3, 4]).astype(np.float32),
    },
    "scalar_bias": {
        "inputA": np.random.ranf([3, 6]).astype(np.float32),
        "inputB": np.random.ranf([6, 4]).astype(np.float32),
        "inputC": np.array(0.5, dtype=np.float32),  # scalar value
    },
    "single_elem_vector_bias": {
        "inputA": np.random.ranf([3, 6]).astype(np.float32),
        "inputB": np.random.ranf([6, 4]).astype(np.float32),
        "inputC": np.array([0.5], dtype=np.float32),  # 1D tensor with shape [1]
    }
}

for name, inputs in gemm_dynamic_inputs_testcases.items():
    generate_gemm_dynmaic_inputs(
        f"test_gemm_3inputs_{name}",
        inputs["inputA"],
        inputs["inputB"],
        inputs["inputC"],
        "data",
        "models"
    )

## gemm with external data.

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnx.external_data_helper import convert_model_to_external_data
import os
import onnxruntime as ort

input_dim = 8
output_dim = 32
batch_dim = 4
onnx_model_path = "gemm_external_data.onnx"
B_filename = "gemm_external_data_B"
C_filename = "gemm_external_data_C"

A_data = np.random.randn(batch_dim, input_dim).astype(np.float32)  # Batch size = 1

A = helper.make_tensor_value_info("A", TensorProto.FLOAT, A_data.shape)
Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [batch_dim, output_dim])

np.random.seed(0)
B_data = np.random.randn(input_dim, output_dim).astype(np.float32)
C_data = np.random.randn(output_dim).astype(np.float32)

B_tensor = numpy_helper.from_array(B_data, name="B")
C_tensor = numpy_helper.from_array(C_data, name="C")

gemm_node = helper.make_node("Gemm", ["A", "B", "C"], ["Y"], alpha=1.0, beta=1.0, transB=0)
graph = helper.make_graph([gemm_node], "GEMMGraph", [A], [Y], [B_tensor, C_tensor])
model = helper.make_model(graph)
onnx.checker.check_model(model)

convert_model_to_external_data(
    model,
    all_tensors_to_one_file=False,
    size_threshold=0,  # Force all tensors to external
    convert_attribute=False
)

for initializer in model.graph.initializer:
    if initializer.name == "B":
        initializer.external_data[0].value = B_filename
    elif initializer.name == "C":
        initializer.external_data[0].value = C_filename

onnx.save_model(model, onnx_model_path)

session = ort.InferenceSession(onnx_model_path)
outputs = session.run(None, {"A": A_data})
Y_data = outputs[0]

np.save("input_test_gemm_external_data.npy", A_data)
np.save("output_test_gemm_external_data.npy", Y_data)

# ########################## ReduceSum with Dynamic Batch ##########################
input_np = np.random.rand(2, 4, 4, 4).astype("float32")
inputs = [onnx.helper.make_tensor_value_info("input1", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[input_np.dtype], shape=('?', 4, 4, 4))]

axis_np = np.array([1]).astype(np.int64)
axis_tensor = onnx.helper.make_tensor('axis_tensor', data_type=onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[axis_np.dtype], dims=axis_np.shape, vals=axis_np)

outputs = [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, shape=(2, 1, 4, 4))]

nodes = [onnx.helper.make_node("ReduceSum", ["input1", "axis_tensor"], ["output"], keepdims=1)]

graph = onnx.helper.make_graph(nodes,
                            "reduce_sum",
                            inputs,
                            outputs, initializer=[axis_tensor])
onnx_model = onnx.helper.make_model(graph)

output_np = np.sum(input_np, axis=1, keepdims=1)
save_data_and_onnx_model("reduce_sum_axis_dynamic_batch", input_np, output_np, onnx_model)


# ########################## DivBroadcast ##########################
input_np = np.random.rand(1, 4).astype("float32")
input2_np = np.random.rand(1, 1).astype(np.float32)
inputs = [onnx.helper.make_tensor_value_info("input1", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[input_np.dtype], shape=input_np.shape), \
    onnx.helper.make_tensor_value_info("input2", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[input2_np.dtype], shape=input2_np.shape)]

outputs = [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, shape=(1, 4))]

nodes = [onnx.helper.make_node("Div", ["input1", "input2"], ["output"])]

graph = onnx.helper.make_graph(nodes,
                            "div_test",
                            inputs,
                            outputs)
onnx_model = onnx.helper.make_model(graph)

output_np = input_np/input2_np
save_data_and_onnx_model_multy_inputs("div_test_1x1", [input_np, input2_np], output_np, onnx_model)


###################### GatherMulti #################################
N, C, H, W = 2, 3, 8, 7
axis = 2 # H

input = np.random.rand(N, C, H, W).astype(np.float32)
idx = np.random.randint(low=1, high=H, size=(3, 4), dtype=np.int32)
output = np.take(input, idx, axis=axis)

inputs = [onnx.helper.make_tensor_value_info("x", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[input.dtype], shape=input.shape)]
outputs = [onnx.helper.make_tensor_value_info("y", onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[output.dtype], shape=output.shape)]

nodes = [onnx.helper.make_node("Constant", [], ["idx"], value=onnx.numpy_helper.from_array(idx)), onnx.helper.make_node("Gather", ["x", "idx"], ["y"], axis=axis)]
graph = onnx.helper.make_graph(nodes, "gather_multi", inputs, outputs)
onnx_model = onnx.helper.make_model(graph)

save_data_and_onnx_model("gather_multi", input, output, onnx_model)

###################### Tile #################################

# input & output are taken from onnx conformance test 'test_tile'

def generate_onnx_single_operator(single_op, onnx_name, save_prefix="./models"):
    # Create inputs (ValueInfoProto)
    inputs = []
    input_names = []
    initializers = []
    for name, prop in single_op.get("inputs").items():
        input_names.append(name)

        dtype = prop.get("dtype")
        shape = prop.get("shape")
        inputs.append(
            helper.make_tensor_value_info(name, dtype, shape)
        )
        initializer = prop.get("initializer")
        if initializer is not None:
            initializers.append(
                helper.make_tensor(name, dtype, shape, initializer)
            )

    # Create outputs (ValueInfoProto)
    outputs = []
    output_names = []
    for name, prop in single_op.get("outputs").items():
        output_names.append(name)

        dtype = prop.get("dtype")
        shape = prop.get("shape")
        outputs.append(
            helper.make_tensor_value_info(name, dtype, shape)
        )

    # Create a node (NodeProto)
    attributes = single_op.get("attributes", {})
    node_def = onnx.helper.make_node(
        single_op.get("op_name"),
        inputs=input_names,
        outputs=output_names,
        **attributes,
    )

    # Create the graph (GraphProto)
    graph_def = helper.make_graph(
        [node_def],        # nodes
        onnx_name,         # name
        inputs,            # inputs
        outputs,           # outputs
        initializers       # initializer
    )

    # Create the model (ModelProto)
    model_def = helper.make_model(graph_def, producer_name="github.com/opencv/opencv_extra")
    onnx.checker.check_model(model_def)
    onnx.save(model_def, "models/{}.onnx".format(onnx_name))

    return True

tile=dict(
    op_name="Tile",
    inputs=dict(
        input=dict(
            dtype=TensorProto.FLOAT,
            shape=[2, 3, 4, 5],
        ),
        repeats=dict(
            dtype=TensorProto.INT64,
            shape=[4],
            initializer=np.array([7, 6, 4, 2], dtype=np.int64)
        ),
    ),
    outputs=dict(
        y=dict(
            dtype=TensorProto.FLOAT,
            shape=[14, 18, 16, 10]
        )
    )
)

generate_onnx_single_operator(tile, "tile")

# Tile-1 (opset 1) form: 3 inputs (input, tiles, axis). A negative axis is
# valid here and is normalized against the input rank; before the bound was
# added the parser indexed the repeats buffer with the raw axis.
def generate_tile_neg_axis(name="tile_neg_axis"):
    inp = np.random.randn(2, 3, 4, 5).astype(np.float32)
    tiles = np.array([3], dtype=np.int64)
    axis = np.array([-1], dtype=np.int64)

    reps = [1] * inp.ndim
    reps[int(axis[0])] = int(tiles[0])
    out = np.tile(inp, reps)

    X = onnx.helper.make_tensor_value_info("input", TensorProto.FLOAT, list(inp.shape))
    Y = onnx.helper.make_tensor_value_info("output", TensorProto.FLOAT, list(out.shape))
    tiles_init = onnx.helper.make_tensor("tiles", TensorProto.INT64, [1], tiles)
    axis_init = onnx.helper.make_tensor("axis", TensorProto.INT64, [1], axis)
    node = onnx.helper.make_node("Tile", inputs=["input", "tiles", "axis"], outputs=["output"])
    graph = onnx.helper.make_graph([node], name, [X], [Y], [tiles_init, axis_init])
    model = onnx.helper.make_model(graph, producer_name="github.com/opencv/opencv_extra",
                                   opset_imports=[onnx.helper.make_opsetid("", 1)])
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))
    np.save("data/input_{}.npy".format(name), inp)
    np.save("data/output_{}.npy".format(name), np.ascontiguousarray(out))

generate_tile_neg_axis()

def generate_empty_constant_int64(name="empty_constant_int64"):
    data = np.array([10, 20, 30], dtype=np.int64)   # runtime input keeps the Concat un-foldable

    empty_tensor = onnx.helper.make_tensor("empty_val", TensorProto.INT64, [0], vals=[])
    const_node = onnx.helper.make_node("Constant", [], ["empty_const"], value=empty_tensor)
    concat_node = onnx.helper.make_node("Concat", ["data", "empty_const"], ["output"], axis=0)

    X = onnx.helper.make_tensor_value_info("data", TensorProto.INT64, [3])
    Y = onnx.helper.make_tensor_value_info("output", TensorProto.INT64, [3])
    graph = onnx.helper.make_graph([const_node, concat_node], name, [X], [Y])
    model = onnx.helper.make_model(graph, producer_name=name,
                                   opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

    import onnxruntime as ort
    sess = ort.InferenceSession("models/{}.onnx".format(name))
    out = sess.run(["output"], {"data": data})[0]
    np.save("data/input_{}.npy".format(name), data)
    np.save("data/output_{}.npy".format(name), out)

generate_empty_constant_int64()

def gen_layer_norm_expanded(input_shape=[1, 4, 5], axis=-1, constant_as_initializers=False):
    X = onnx.helper.make_tensor_value_info("X", onnx.TensorProto.FLOAT, input_shape)
    Y = onnx.helper.make_tensor_value_info("Y", onnx.TensorProto.FLOAT, input_shape)
    nodes = []
    initializers = []

    class NodeNameManager:
        def __init__(self):
            self.name_dict = dict()

        def get_name(self, op_type):
            if op_type in self.name_dict:
                self.name_dict[op_type] += 1
            else:
                self.name_dict[op_type] = 0

            return "{}.{}".format(op_type, self.name_dict[op_type])

    node_name_manager = NodeNameManager()

    def make_node(op_type, inputs=None, outputs=None, *args, **kwargs):
        nonlocal node_name_manager, nodes
        node_name = node_name_manager.get_name(op_type)

        if inputs is None:
            inputs = [nodes[-1].output[0]]
        if outputs is None:
            outputs = ["{}.out".format(node_name)]
        return [onnx.helper.make_node(op_type, inputs, outputs, *args, **kwargs)]

    def make_node_with_constant(op_type, constant_value, inputs=None, outputs=None, is_constant_scalar=False):
        nonlocal node_name_manager, nodes, initializers, constant_as_initializers
        node_name = node_name_manager.get_name(op_type)

        constant_shape = [] if is_constant_scalar else constant_value.shape
        tensor = onnx.helper.make_tensor(
            "Const.{}.tensor".format(node_name),
            onnx.mapping.NP_TYPE_TO_TENSOR_TYPE[constant_value.dtype],
            constant_shape,
            vals=constant_value
        )
        if inputs is None:
            inputs = [nodes[-1].output[0]]
        if outputs is None:
            outputs = ["{}.out".format(node_name)]

        if constant_as_initializers:
            inputs = inputs + [tensor.name]
            initializers += [tensor]
            return [onnx.helper.make_node(op_type, inputs, outputs, node_name)]
        else:
            node_const = onnx.helper.make_node("Constant", [], ["Const.{}.out".format(node_name)], value=tensor)
            inputs = inputs + [node_const.output[0]]
            return [node_const, onnx.helper.make_node(op_type, inputs, outputs, node_name)]

    #   -> ReduceMean ->     -> Pow(2) -> ReduceMean -> Add(epsilon) -> Sqrt ->
    # x                  Sub                                                    Div -> Mul(weight) -> Add(bias)
    #   --------------->     ------------------------------------------------->

    nodes += make_node("ReduceMean", inputs=["X"], axes=np.array([axis], dtype=np.int64))
    nodes += make_node("Sub", inputs=["X", nodes[-1].output[0]])
    node_sub_0_outname = nodes[-1].output[0]
    nodes += make_node_with_constant("Pow", np.array([2], dtype=np.float32), is_constant_scalar=True)
    nodes += make_node("ReduceMean", axes=np.array([axis], dtype=np.int64))
    nodes += make_node_with_constant("Add", np.array([1e-5], dtype=np.float32), is_constant_scalar=True)
    nodes += make_node("Sqrt")
    nodes += make_node("Div", inputs=[node_sub_0_outname, nodes[-1].output[0]])
    nodes += make_node_with_constant("Mul", np.random.rand(*input_shape[axis:]).astype(np.float32))
    nodes += make_node_with_constant("Add", np.random.rand(*input_shape[axis:]).astype(np.float32), outputs=["Y"])

    graph_name = "layer_norm_expanded"
    if constant_as_initializers:
        graph_name += "with_initializers"
    graph_def = onnx.helper.make_graph(
        nodes,
        graph_name,
        [X],
        [Y],
        initializers
    )
    model_def = onnx.helper.make_model(graph_def, producer_name="github.com/opencv/opencv_extra")
    onnx.checker.check_model(model_def)
    shape_inferred_model_def = onnx.shape_inference.infer_shapes(model_def)
    onnx.save(shape_inferred_model_def, "models/{}.onnx".format(graph_name))

    # infer & save data
    input_blob = np.random.rand(*input_shape).astype(np.float32)

    import onnxruntime as ort
    sess = ort.InferenceSession("models/{}.onnx".format(graph_name))
    output_blobs = sess.run(["Y"], {"X": input_blob})
    np.save("data/input_{}.npy".format(graph_name), input_blob)
    np.save("data/output_{}.npy".format(graph_name), output_blobs[0])

gen_layer_norm_expanded()
gen_layer_norm_expanded(constant_as_initializers=True)

def generate_simplified_layer_normalization(name="simplified_layer_normalization"):
    np.random.seed(0x12345)
    B, S, H = 1, 4, 8
    eps = 1e-5
    x = np.random.randn(B, S, H).astype(np.float32)
    scale = np.random.randn(H).astype(np.float32)

    def init(nm, arr):
        return onnx.helper.make_tensor(nm, TensorProto.FLOAT, list(arr.shape), arr.tobytes(), raw=True)
    X = onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [B, S, H])
    Y = onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [B, S, H])

    node = onnx.helper.make_node("SimplifiedLayerNormalization", ["x", "scale"], ["y"],
                                 domain="com.microsoft", axis=-1, epsilon=eps)
    graph = onnx.helper.make_graph([node], name, [X], [Y], [init("scale", scale)])
    model = onnx.helper.make_model(graph, producer_name=name,
        opset_imports=[onnx.helper.make_opsetid("", 13), onnx.helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

    eps_t = onnx.helper.make_tensor("eps", TensorProto.FLOAT, [], [eps])
    ref_nodes = [
        onnx.helper.make_node("Mul", ["x", "x"], ["sq"]),
        onnx.helper.make_node("ReduceMean", ["sq"], ["ms"], axes=[-1], keepdims=1),
        onnx.helper.make_node("Add", ["ms", "eps"], ["mse"]),
        onnx.helper.make_node("Sqrt", ["mse"], ["rms"]),
        onnx.helper.make_node("Div", ["x", "rms"], ["xn"]),
        onnx.helper.make_node("Mul", ["xn", "scale"], ["y"]),
    ]
    ref_graph = onnx.helper.make_graph(ref_nodes, name + "_ref", [X], [Y],
                                       [init("scale", scale), eps_t])
    ref_model = onnx.helper.make_model(ref_graph,
        opset_imports=[onnx.helper.make_opsetid("", 13)])
    ref_model.ir_version = 9
    onnx.checker.check_model(ref_model)

    import onnxruntime as ort
    sess = ort.InferenceSession(ref_model.SerializeToString())
    y = sess.run(["y"], {"x": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), y)

generate_simplified_layer_normalization()

def generate_matmulnbits(name, bits, K=32, block_size=16, M=3, N=4, zero_point=False,
                         empty_tail=False):
    np.random.seed(0x12345)
    n_blk = (K + block_size - 1) // block_size   # ceil: K need not divide block_size (last block may be partial)
    elems_per_byte = 8 // bits

    A = (np.random.randn(M, K) * 0.3).astype(np.float32)
    q = np.random.randint(0, 1 << bits, size=(N, n_blk, block_size)).astype(np.int32)
    scales = (np.random.randn(N, n_blk) * 0.1).astype(np.float32)

    blob = np.zeros((N, n_blk, block_size * bits // 8), np.uint8)
    for n in range(N):
        for b in range(n_blk):
            for i in range(block_size):
                byte, e = i // elems_per_byte, i % elems_per_byte
                blob[n, b, byte] |= (int(q[n, b, i]) & ((1 << bits) - 1)) << (e * bits)

    B = onnx.helper.make_tensor("B", TensorProto.UINT8, list(blob.shape), blob.tobytes(), raw=True)
    sc = onnx.helper.make_tensor("scales", TensorProto.FLOAT, list(scales.shape), scales.reshape(-1))
    inits, ins = [B, sc], ["A", "B", "scales"]
    if zero_point:
        # One zero point per block, packed like the weights: 8/bits of them to a byte.
        zpv = np.random.randint(0, 1 << bits, size=(N, n_blk)).astype(np.int32)
        zpb = np.zeros((N, (n_blk + elems_per_byte - 1) // elems_per_byte), np.uint8)
        for n in range(N):
            for b in range(n_blk):
                byte, e = b // elems_per_byte, b % elems_per_byte
                zpb[n, byte] |= (int(zpv[n, b]) & ((1 << bits) - 1)) << (e * bits)
        inits.append(onnx.helper.make_tensor("zp", TensorProto.UINT8, list(zpb.shape),
                                             zpb.tobytes(), raw=True))
        ins.append("zp")
    if empty_tail:
        ins += ["", ""]   # g_idx and bias named but omitted
    node = onnx.helper.make_node("MatMulNBits", ins, ["Y"],
                                 domain="com.microsoft", K=K, N=N, bits=bits, block_size=block_size)
    X = onnx.helper.make_tensor_value_info("A", TensorProto.FLOAT, [M, K])
    Yv = onnx.helper.make_tensor_value_info("Y", TensorProto.FLOAT, [M, N])
    graph = onnx.helper.make_graph([node], name, [X], [Yv], inits)
    model = onnx.helper.make_model(graph, producer_name=name,
        opset_imports=[onnx.helper.make_opsetid("", 13), onnx.helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

    import onnxruntime as ort
    sess = ort.InferenceSession("models/{}.onnx".format(name))
    Y = sess.run(["Y"], {"A": A})[0]
    np.save("data/input_{}.npy".format(name), A)
    np.save("data/output_{}.npy".format(name), Y)

generate_matmulnbits("matmulnbits", 4)
generate_matmulnbits("matmulnbits_8bits", 8)
generate_matmulnbits("matmulnbits_partial_block", 4, K=34, block_size=16)
# M=1 takes a different kernel than M>1. block_size 16 and 32 straddle the width at
# which a block stops filling one vector.
generate_matmulnbits("matmulnbits_gemv", 4, K=128, block_size=32, M=1, N=32)
generate_matmulnbits("matmulnbits_gemv_bs16", 4, K=128, block_size=16, M=1, N=32)
generate_matmulnbits("matmulnbits_gemv_partial", 4, K=130, block_size=32, M=1, N=32)
generate_matmulnbits("matmulnbits_gemv_8bits", 8, K=128, block_size=32, M=1, N=32)
# Asymmetric: a stored zero point per block instead of the symmetric 2^(bits-1).
generate_matmulnbits("matmulnbits_zp", 4, K=128, block_size=32, M=3, N=32, zero_point=True)
generate_matmulnbits("matmulnbits_gemv_zp", 4, K=128, block_size=32, M=1, N=32, zero_point=True)
# n_blk=5 is odd, so the last zero-point byte holds only one of its two nibbles.
generate_matmulnbits("matmulnbits_gemv_zp_oddblk", 4, K=80, block_size=16, M=1, N=32,
                     zero_point=True)
# Six inputs with the last two empty: the zero points must still be read.
generate_matmulnbits("matmulnbits_zp_empty_tail", 4, K=128, block_size=32, M=1, N=32,
                     zero_point=True, empty_tail=True)

def generate_gather_block_quantized(name, bits=4, block_size=32, V=32, cols=64,
                                    indices=None, zero_point=True):
    np.random.seed(0x12345)
    epb = 8 // bits                      # values packed per byte
    qdim = cols * epb                    # unpacked width of one gathered row
    n_blk = (qdim + block_size - 1) // block_size
    idx = np.array([[1, 3]] if indices is None else indices, np.int64)

    data = np.random.randint(0, 256, size=(V, cols)).astype(np.uint8)
    scales = (np.random.rand(V, n_blk) * 0.1 + 0.01).astype(np.float32)

    ins = ["w", "ids", "s"]
    inits = [onnx.helper.make_tensor("w", TensorProto.UINT8, list(data.shape),
                                     data.tobytes(), raw=True),
             onnx.helper.make_tensor("s", TensorProto.FLOAT, list(scales.shape),
                                     scales.reshape(-1))]
    if zero_point:
        zpb = np.random.randint(0, 256,
                                size=(V, (n_blk + epb - 1) // epb)).astype(np.uint8)
        inits.append(onnx.helper.make_tensor("zp", TensorProto.UINT8, list(zpb.shape),
                                             zpb.tobytes(), raw=True))
        ins.append("zp")

    node = onnx.helper.make_node("GatherBlockQuantized", ins, ["Y"], domain="com.microsoft",
                                 bits=bits, block_size=block_size,
                                 gather_axis=0, quantize_axis=1)
    I = onnx.helper.make_tensor_value_info("ids", TensorProto.INT64, list(idx.shape))
    Y = onnx.helper.make_tensor_value_info("Y", TensorProto.FLOAT,
                                           list(idx.shape) + [qdim])
    graph = onnx.helper.make_graph([node], name, [I], [Y], inits)
    model = onnx.helper.make_model(graph, producer_name=name,
        opset_imports=[onnx.helper.make_opsetid("", 13), onnx.helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

    import onnxruntime as ort
    # The operator zeroes the slice of an out-of-range index. onnxruntime 1.31 does so too, but
    # 1.30 throws, so those rows are run with a stand-in and zeroed afterwards under either.
    bad = (idx < -V) | (idx >= V)
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(
        ["Y"], {"ids": np.where(bad, 0, idx)})[0]
    out[bad] = 0
    np.save("data/input_{}.npy".format(name), idx)
    np.save("data/output_{}.npy".format(name), out)

generate_gather_block_quantized("gather_block_quantized")
generate_gather_block_quantized("gather_block_quantized_nozp", zero_point=False)
generate_gather_block_quantized("gather_block_quantized_8bits", bits=8, cols=64)
# cols=20 gives 40 values in 3 blocks of 16: an odd block count and a partial last block,
# the case where a flat zero-point index would cross into the next row.
generate_gather_block_quantized("gather_block_quantized_oddblk", block_size=16, cols=20)
# Negative indices wrap, and a repeated one must dequantize to the same row.
generate_gather_block_quantized("gather_block_quantized_negidx", indices=[[-1, 2, 2]])
# V=32, so 32 and -33 are the first index past each end: both slices must come back zero.
generate_gather_block_quantized("gather_block_quantized_oob", indices=[[0, 32, -33, 2]])

def generate_gather_block_quantized_uint4(name="gather_block_quantized_uint4"):
    # uint4 data loads one value per byte, which the packed uint8 kernel would read as twice the
    # columns. 16 columns in one block of 32 pass its scales check, so it would be silent; the
    # importer must refuse it. No reference output: the model is only loaded.
    data = (np.arange(32 * 16) % 16).astype(np.uint8)
    w = onnx.helper.make_tensor("w", TensorProto.UINT4, [32, 16], data.tolist())
    s = numpy_helper.from_array(np.full((32, 1), 0.1, np.float32), "s")
    node = onnx.helper.make_node("GatherBlockQuantized", ["w", "ids", "s"], ["Y"],
                                 domain="com.microsoft", bits=4, block_size=32,
                                 gather_axis=0, quantize_axis=1)
    I = onnx.helper.make_tensor_value_info("ids", TensorProto.INT64, [1, 2])
    Y = onnx.helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 2, 16])
    graph = onnx.helper.make_graph([node], name, [I], [Y], [w, s])
    model = onnx.helper.make_model(graph, producer_name=name,
        opset_imports=[onnx.helper.make_opsetid("", 21), onnx.helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

generate_gather_block_quantized_uint4()

def generate_gqa_window_bias(name="gqa_window_bias", per_head=False):
    # total_sequence_length 9 against local_window_size 4, so the window really truncates,
    # and an additive attention_bias on top. onnxruntime inputs 9 and 10 are left empty.
    # Saved inputs, in the order the test feeds them:
    #   0 query  1 key  2 value  3 past_key  4 past_value  5 seqlens_k  6 attention_bias
    np.random.seed(0x12345)
    B, S, NH, KVH, HS, PAST, WIN = 1, 1, 2, 1, 8, 8, 4
    TOT = PAST + S

    q = (np.random.randn(B, S, NH * HS) * 0.3).astype(np.float32)
    k = (np.random.randn(B, S, KVH * HS) * 0.3).astype(np.float32)
    v = (np.random.randn(B, S, KVH * HS) * 0.3).astype(np.float32)
    pk = (np.random.randn(B, KVH, PAST, HS) * 0.3).astype(np.float32)
    pv = (np.random.randn(B, KVH, PAST, HS) * 0.3).astype(np.float32)
    sl = np.array([TOT - 1], np.int32)
    tsl = np.array(TOT, np.int32)
    # A per-head bias has to reach its own head; one shared across heads broadcasts.
    NB = NH if per_head else 1
    bias = (np.random.randn(B, NB, S, TOT) * 0.5).astype(np.float32)

    node = onnx.helper.make_node(
        "GroupQueryAttention",
        ["query", "key", "value", "past_key", "past_value", "seqlens_k",
         "total_sequence_length", "", "", "", "attention_bias"],
        ["output", "present_key", "present_value"], domain="com.microsoft",
        num_heads=NH, kv_num_heads=KVH, local_window_size=WIN)

    def vi(n, t, sh):
        return onnx.helper.make_tensor_value_info(n, t, sh)

    ins = [vi("query", TensorProto.FLOAT, [B, S, NH * HS]),
           vi("key", TensorProto.FLOAT, [B, S, KVH * HS]),
           vi("value", TensorProto.FLOAT, [B, S, KVH * HS]),
           vi("past_key", TensorProto.FLOAT, [B, KVH, PAST, HS]),
           vi("past_value", TensorProto.FLOAT, [B, KVH, PAST, HS]),
           vi("seqlens_k", TensorProto.INT32, [B]),
           vi("total_sequence_length", TensorProto.INT32, []),
           vi("attention_bias", TensorProto.FLOAT, [B, NB, S, TOT])]
    outs = [vi("output", TensorProto.FLOAT, None),
            vi("present_key", TensorProto.FLOAT, None),
            vi("present_value", TensorProto.FLOAT, None)]
    model = onnx.helper.make_model(onnx.helper.make_graph([node], name, ins, outs),
        opset_imports=[onnx.helper.make_opsetid("", 13), onnx.helper.make_opsetid("com.microsoft", 1)])
    model.ir_version = 9
    onnx.save(model, "models/{}.onnx".format(name))

    import onnxruntime as ort
    feeds = dict(query=q, key=k, value=v, past_key=pk, past_value=pv,
                 seqlens_k=sl, total_sequence_length=tsl, attention_bias=bias)
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(["output"], feeds)[0]
    for i, a in enumerate([q, k, v, pk, pv, sl, bias]):
        np.save("data/input_{}_{}.npy".format(name, i), a)
    np.save("data/output_{}.npy".format(name), out)

generate_gqa_window_bias()
generate_gqa_window_bias("gqa_window_bias_perhead", per_head=True)

def generate_resize_1d_linear(name="resize_1d_linear"):
    # Rank-3 (N,C,W) Resize with linear/half_pixel: a 1-D resize of the last axis.
    np.random.seed(0x12345)
    C, W, W_out = 4, 7, 13
    x = np.random.randn(1, C, W).astype(np.float32)

    sizes = onnx.helper.make_tensor("sizes", TensorProto.INT64, [3], vals=[1, C, W_out])
    resize = onnx.helper.make_node("Resize", ["x", "", "", "sizes"], ["y"],
                                   mode="linear", coordinate_transformation_mode="half_pixel")

    X = onnx.helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, W])
    Y = onnx.helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, C, W_out])
    graph = onnx.helper.make_graph([resize], name, [X], [Y], [sizes])
    model = onnx.helper.make_model(graph, producer_name=name,
                                   opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

    import onnxruntime as ort
    sess = ort.InferenceSession("models/{}.onnx".format(name))
    out = sess.run(["y"], {"x": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

generate_resize_1d_linear()

def generate_resize_no_scales(name="resize_no_scales"):
    # Resize carrying the data input only. roi/scales/sizes are all optional in
    # the operator schema, so this passes onnx.checker, but the importer resolved
    # "scales" at input index 2 for the opset-11+ layout and read past the node's
    # input list. Load-only model, no reference data.
    X = onnx.helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 1, 4, 4])
    Y = onnx.helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 1, 4, 4])
    resize = onnx.helper.make_node("Resize", ["X"], ["Y"], mode="nearest")
    graph = onnx.helper.make_graph([resize], name, [X], [Y])
    model = onnx.helper.make_model(graph, producer_name=name,
                                   opset_imports=[onnx.helper.make_opsetid("", 13)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

generate_resize_no_scales()

def generate_qconv_bias_case(name, x_scale, w_scale, w_zp, num_out, bias):
    # QLinearConv with constant x_scale, w_scale and int32 bias. The importer
    # folds the bias to float using x_scale[0] and the per-channel w_scale, so
    # these inputs must agree with each other. Load-only model, no reference data.
    X = onnx.helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 1, 2, 2])
    Y = onnx.helper.make_tensor_value_info("y", TensorProto.UINT8, [1, num_out, 2, 2])
    inits = [
        onnx.numpy_helper.from_array(x_scale, "x_scale"),
        onnx.numpy_helper.from_array(np.array(0, dtype=np.uint8), "x_zp"),
        onnx.numpy_helper.from_array(np.ones((num_out, 1, 1, 1), dtype=np.int8), "w"),
        onnx.numpy_helper.from_array(w_scale, "w_scale"),
        onnx.numpy_helper.from_array(w_zp, "w_zp"),
        onnx.numpy_helper.from_array(np.array(0.25, dtype=np.float32), "y_scale"),
        onnx.numpy_helper.from_array(np.array(0, dtype=np.uint8), "y_zp"),
        onnx.numpy_helper.from_array(bias, "B"),
    ]
    node = onnx.helper.make_node("QLinearConv",
                                 ["x", "x_scale", "x_zp", "w", "w_scale", "w_zp", "y_scale", "y_zp", "B"],
                                 ["y"])
    graph = onnx.helper.make_graph([node], name, [X], [Y], initializer=inits)
    model = onnx.helper.make_model(graph, producer_name=name,
                                   opset_imports=[onnx.helper.make_opsetid("", 10)])
    model.ir_version = 7
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

# Per-channel w_scale with 64 entries but a 1-element bias: the fold loop ran
# over w_scale and wrote past the bias buffer.
generate_qconv_bias_case("qconv_bias_scale_mismatch",
                         x_scale=np.array(0.5, dtype=np.float32),
                         w_scale=np.full(64, 0.1, dtype=np.float32),
                         w_zp=np.zeros(64, dtype=np.int8),
                         num_out=64, bias=np.array([7], dtype=np.int32))
# Empty x_scale: the fold read x_scale[0] unconditionally.
generate_qconv_bias_case("qconv_empty_x_scale",
                         x_scale=np.zeros(0, dtype=np.float32),
                         w_scale=np.array(0.1, dtype=np.float32),
                         w_zp=np.array(0, dtype=np.int8),
                         num_out=1, bias=np.array([7], dtype=np.int32))

################# GELU #################

x = torch.randn(1, 5, 20)
gelu = nn.GELU()
save_data_and_model("gelu", x, gelu)

gelu_approximation = nn.GELU('tanh')
save_data_and_model("gelu_approximation", x, gelu_approximation)

# Test data for a part of model: https://huggingface.co/openai/clip-vit-base-patch32
input = np.random.standard_normal((1, 1, 3)).astype(np.float32)
embedding = np.array([4, 5, 6], dtype=np.float32)
data = np.random.standard_normal((2, 3)).astype(np.float32)
indices = np.array([[0, 1]], dtype=np.int64)

output = np.concatenate((embedding.reshape(1, 1, 3), input), axis=1) + np.take(data, indices, axis=0)

embedding = onnx.numpy_helper.from_array(embedding, name='embedding')
X = onnx.helper.make_tensor_value_info('input', onnx.TensorProto.FLOAT, input.shape)
Y = onnx.helper.make_tensor_value_info('output', onnx.TensorProto.FLOAT, output.shape)

shape = np.array([1, 1, 1], dtype=np.int64)
shape = onnx.numpy_helper.from_array(shape, name='shape')
expand = onnx.helper.make_node("Expand", inputs=['embedding', 'shape'], outputs=['expand'])

one = np.array([1, 1, 1], dtype=np.float32)
one = onnx.numpy_helper.from_array(one, name='one')
mul = onnx.helper.make_node("Mul", inputs=['input', 'one'], outputs=['input_mul'])

concat = onnx.helper.make_node("Concat", inputs=['expand', 'input_mul'], outputs=['concat'], axis=1)

data = onnx.numpy_helper.from_array(data, name='data')
indices = onnx.numpy_helper.from_array(indices, name='indices')

gather = onnx.helper.make_node("Gather", inputs=['data', 'indices'], outputs=['gather'])
add = onnx.helper.make_node("Add", inputs=['concat', 'gather'], outputs=['output'])

name = "clip-vit-base-head"
graph = onnx.helper.make_graph([mul, expand, concat, gather, add], name, [X], [Y], [embedding, data, indices, shape, one])

model = onnx.helper.make_model(graph, producer_name=name)
onnx.save(model, os.path.join("models", name + ".onnx"))

input_files = os.path.join("data", "input_" + name)
np.save(input_files, input.data)
output_files = os.path.join("data", "output_" + name)
np.save(output_files, np.ascontiguousarray(output.data))

## tf_half_pixel_for_nn
@tf.function
def tf_resize_nearest(x):
    return tf.compat.v1.image.resize_nearest_neighbor(x, size=(5, 6), align_corners=False, half_pixel_centers=True)
save_data_and_tf_function(tf_resize_nearest, "tf_half_pixel_for_nn", np.random.rand(1, 2, 3, 2))

################# Sum #################

class Sum(nn.Module):
    def __init__(self, dims, keepdim):
        super(Sum, self).__init__()
        self.dims = dims
        self.keepdim = keepdim

    def forward(self, x):
        #print(x.dtype, x.sum(dim=self.dims, keepdim=self.keepdim, dtype=x.dtype).dtype)
        return torch.sum(x, dim=self.dims, keepdim=self.keepdim, dtype=x.dtype)

# Different bihavior in Pytorch and ONNX: Pytorch converts values to int64, ONNX doesn't
# x = torch.randint(100, 200, (2, 3, 4, 5), dtype=torch.int32)
# save_data_and_model("reduce_sum_int32", x, Sum((2, 3), keepdim=False), version=18)

x = torch.randint(1000000000000000, 1000000000000200, (3, 4, 5, 6), dtype=torch.int64)
save_data_and_model("reduce_sum_int64", x, Sum((1,), keepdim=False), version=18)

################# Scatter #################

class Scatter(nn.Module):
    def __init__(self, dim):
        super(Scatter, self).__init__()
        self.dim = dim

    def forward(self, x, y, indices):
        return torch.scatter(x, self.dim, indices, y)

x = torch.randint(100, 200, (2, 3, 10, 7), dtype=torch.int32)
y = torch.randint(100, 200, (2, 3, 5, 7), dtype=torch.int32)
indices = torch.zeros((2, 3, 5, 7), dtype=torch.int64)
for i in range(5):
    indices[:, :, i, :] = 7 - i
save_data_and_model_multy_inputs("scatter_int32", (x, y, indices), Scatter(2), version=18)

x = torch.randint(1000000000000000, 1000000000000200, (2, 9, 3, 2), dtype=torch.int64)
y = torch.randint(1000000000000000, 1000000000000200, (2, 4, 3, 2), dtype=torch.int64)
indices = torch.zeros((2, 4, 3, 2), dtype=torch.int64)
for i in range(4):
    indices[:, i, :, :] = 2 + i
save_data_and_model_multy_inputs("scatter_int64", (x, y, indices), Scatter(1), version=18)

################# Tile #################

class Tile(nn.Module):
    def __init__(self, dims):
        super(Tile, self).__init__()
        self.dims = dims

    def forward(self, x):
        return x.repeat(self.dims)

x = torch.randint(100, 200, (2, 3, 4, 5), dtype=torch.int32)
save_data_and_model("tile_int32", x, Tile((1, 1, 2, 3)), version=18)

x = torch.randint(1000000000000000, 1000000000000200, (3, 4, 5, 6), dtype=torch.int64)
save_data_and_model("tile_int64", x, Tile((1, 1, 1, 2)), version=18)


#####


import os
import numpy as np
import onnx
from onnx import helper, TensorProto

def save_tensor(tensor, path):
    np.save(path, tensor)

def create_prefix_causal_mask(B, N, S, t0):
    """
    Creates a (B, N, S, S) mask.
    1 = Allow attention, 0 = Block attention
    """
    mask = np.zeros((B, N, S, S), dtype=np.int32)
    for i in range(S):
        for j in range(S):
            if i < t0:
                if j < t0:
                    mask[:, :, i, j] = 1
            else:
                if j <= i:
                    mask[:, :, i, j] = 1
    return mask

def create_model_3d(path, B, S, N, D, scale):
    H = N * D
    inputs = [
        helper.make_tensor_value_info('Q', TensorProto.FLOAT, [B, S, H]),
        helper.make_tensor_value_info('K', TensorProto.FLOAT, [B, S, H]),
        helper.make_tensor_value_info('V', TensorProto.FLOAT, [B, S, H])
    ]
    node_inputs = ['Q', 'K', 'V']

    inputs.append(helper.make_tensor_value_info('Mask', TensorProto.INT32, [B, N, S, S]))
    node_inputs.append('Mask')

    y_info = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [B, S, H])

    node = helper.make_node(
        'Attention',
        inputs=node_inputs,
        outputs=['Y'],
        name='attention_node',
        domain='',
        q_num_heads=N,
        kv_num_heads=N,
        scale=scale
    )

    graph = helper.make_graph([node], 'Attention3D', inputs, [y_info])
    model = helper.make_model(graph, producer_name='onnx-example', opset_imports=[helper.make_opsetid("", 23)], ir_version=9)
    onnx.save(model, path)

def create_model_4d(path, B, S, N, D, scale):
    inputs = [
        helper.make_tensor_value_info('Q', TensorProto.FLOAT, [B, N, S, D]),
        helper.make_tensor_value_info('K', TensorProto.FLOAT, [B, N, S, D]),
        helper.make_tensor_value_info('V', TensorProto.FLOAT, [B, N, S, D])
    ]
    node_inputs = ['Q', 'K', 'V']

    inputs.append(helper.make_tensor_value_info('Mask', TensorProto.INT32, [B, N, S, S]))
    node_inputs.append('Mask')

    y_info = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [B, N, S, D])

    node = helper.make_node(
        'Attention',
        inputs=node_inputs,
        outputs=['Y'],
        name='attention_node',
        domain='',
        scale=scale
    )

    graph = helper.make_graph([node], 'Attention4D', inputs, [y_info])
    model = helper.make_model(graph, producer_name='onnx-example', opset_imports=[helper.make_opsetid("", 23)], ir_version=9)
    onnx.save(model, path)


B, S, N, D = 1, 256, 4, 111
t0 = int(S/2)


scale = np.sqrt(D)
model_base_dir = os.path.join("models")
data_base_dir = os.path.join("data")
model_3d_path = os.path.join(model_base_dir, 'test_attention_kv_cache_3d.onnx')

create_model_3d(os.path.join(model_base_dir, 'test_attention_kv_cache_3d.onnx'), B, S, N, D, scale)

# 4D Variants
create_model_4d(os.path.join(model_base_dir, 'test_attention_kv_cache_4d.onnx'), B, S, N, D, scale)

################# PriorBox #################

data  = helper.make_tensor_value_info("input_0", TensorProto.FLOAT, [1, 3, 10, 10])
shape = helper.make_tensor_value_info("input_1", TensorProto.FLOAT, [1, 2, 3, 4])
out   = helper.make_tensor_value_info("out",     TensorProto.FLOAT, ["d0", "d1", "d2"])
node = helper.make_node("PriorBox", ["input_1", "input_0"], ["out"],
                         min_size=[2.0, 3.0],
                         max_size=[6.0, 7.0],
                         aspect_ratio=[2.0],
                         flip=1, clip=0,
                         variance=[0.1, 0.1, 0.2, 0.2])
graph = helper.make_graph([node], "prior_box", [data, shape], [out])
onnx.save(helper.make_model(graph, producer_name="prior_box"),
          os.path.join("models", "prior_box.onnx"))

################# Resize Nearest #################

inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, 2, 3])
out = helper.make_tensor_value_info("out",   TensorProto.FLOAT, [1, 1, 4, 6])
roi    = numpy_helper.from_array(np.array([], dtype=np.float32),                  name="roi")
scales = numpy_helper.from_array(np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32), name="scales")
node = helper.make_node("Resize", ["input", "roi", "scales"], ["out"], mode="nearest")
graph = helper.make_graph([node], "Resample", [inp], [out], initializer=[roi, scales])
onnx.save(helper.make_model(graph, producer_name="nearest"),
          os.path.join("models", "nearest.onnx"))

################# Net Input #################

bg1 = helper.make_tensor_value_info("old_style_input_blue_green", TensorProto.FLOAT, [1, 2, 10, 11])
r1  = helper.make_tensor_value_info("different_name_for_red",     TensorProto.FLOAT, [1, 1, 10, 11])
bg2 = helper.make_tensor_value_info("input_layer_blue_green",     TensorProto.FLOAT, [1, 2, 10, 11])
r2  = helper.make_tensor_value_info("old_style_input_red",        TensorProto.FLOAT, [1, 1, 10, 11])
out = helper.make_tensor_value_info("output",                     TensorProto.FLOAT, [1, 3, 10, 11])

node_concat1 = helper.make_node("Concat", inputs=["old_style_input_blue_green", "different_name_for_red"], outputs=["concat1_out"], axis=1)
node_concat2 = helper.make_node("Concat", inputs=["input_layer_blue_green", "old_style_input_red"], outputs=["concat2_out"], axis=1)
node_add = helper.make_node("Add", inputs=["concat1_out", "concat2_out"], outputs=["output"])
graph = helper.make_graph([node_concat1, node_concat2, node_add], "net_input_graph", [bg1, r1, bg2, r2], [out])
onnx.save(helper.make_model(graph, producer_name="opencv_test_generator"), os.path.join("models", "net_input.onnx"))

def generate_attention_shared_shape_reshape(name="attention_shared_shape_reshape"):
    np.random.seed(0x12345)
    S, C, H = 4, 8, 2
    D = C // H

    def w(nm):
        return numpy_helper.from_array((np.random.randn(C, C) / np.sqrt(C)).astype(np.float32), nm)

    def i64(nm, arr):
        return numpy_helper.from_array(np.array(arr, dtype=np.int64), nm)

    initializers = [
        w("Wq"), w("Wk"), w("Wv"),
        numpy_helper.from_array(np.float32(np.sqrt(D)), "div_scalar"),
        i64("q_shape", [-1, S, H, D]), i64("kv_shape", [-1, S, H, D]), i64("out_shape", [-1, S, C]),
        i64("gather_idx", 0), i64("dim0", [0]), i64("dim_S", [S]), i64("dim_C", [C]),
    ]
    nodes = [
        helper.make_node("MatMul", ["X", "Wq"], ["Q"]),
        helper.make_node("MatMul", ["X", "Wk"], ["K"]),
        helper.make_node("MatMul", ["X", "Wv"], ["V"]),
        helper.make_node("Reshape", ["Q", "q_shape"], ["Qr"]),
        helper.make_node("Transpose", ["Qr"], ["Qt"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["K", "kv_shape"], ["Kr"]),
        helper.make_node("Transpose", ["Kr"], ["Kt"], perm=[0, 2, 3, 1]),
        helper.make_node("Reshape", ["V", "kv_shape"], ["Vr"]),
        helper.make_node("Transpose", ["Vr"], ["Vt"], perm=[0, 2, 1, 3]),
        helper.make_node("MatMul", ["Qt", "Kt"], ["qk"]),
        helper.make_node("Div", ["qk", "div_scalar"], ["qk_s"]),
        helper.make_node("Softmax", ["qk_s"], ["attn"], axis=-1),
        helper.make_node("MatMul", ["attn", "Vt"], ["av"]),
        helper.make_node("Transpose", ["av"], ["avt"], perm=[0, 2, 1, 3]),
        helper.make_node("Reshape", ["avt", "out_shape"], ["attn_out"]),
        helper.make_node("Shape", ["Q"], ["shapeQ"]),
        helper.make_node("Gather", ["shapeQ", "gather_idx"], ["gB"], axis=0),
        helper.make_node("Unsqueeze", ["gB", "dim0"], ["gB1"]),
        helper.make_node("Concat", ["gB1", "dim_S", "dim_C"], ["res_shape"], axis=0),
        helper.make_node("Reshape", ["X", "res_shape"], ["Zr"]),
        helper.make_node("Add", ["attn_out", "Zr"], ["Y"]),
    ]
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["B", S, C])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["B", S, C])
    graph = helper.make_graph(nodes, name, [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, "models/{}.onnx".format(name))

    x = (np.random.randn(1, S, C) * 0.5).astype(np.float32)
    import onnxruntime as ort
    sess = ort.InferenceSession("models/{}.onnx".format(name))
    out = sess.run(["Y"], {"X": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

generate_attention_shared_shape_reshape()

def generate_batchnorm_conv_fold(name, C_in, C_out, spatial, ksize, group, stride=1):
    # BatchNorm feeding a conv: fuseBN() folds the scale and shift into the conv weights,
    # which are packed by then, so each weight layout the conv keeps has to be reached.
    np.random.seed(0x12345)
    S = spatial
    W = (np.random.randn(C_out, C_in // group, ksize, ksize) / (C_in * ksize)).astype(np.float32)
    initializers = [
        numpy_helper.from_array(W, "W"),
        numpy_helper.from_array((np.abs(np.random.randn(C_in)) + 0.5).astype(np.float32), "gamma"),
        numpy_helper.from_array(np.random.randn(C_in).astype(np.float32), "beta"),
        numpy_helper.from_array((np.random.randn(C_in) * 0.1).astype(np.float32), "mean"),
        numpy_helper.from_array((np.abs(np.random.randn(C_in)) + 0.5).astype(np.float32), "var"),
    ]
    nodes = [
        helper.make_node("BatchNormalization", ["X", "gamma", "beta", "mean", "var"], ["N"],
                         epsilon=1e-5),
        # The fold refuses a padded conv, and arms the MLAS 1x1 pre-pack only when every
        # stride is stated, so both are explicit here.
        helper.make_node("Conv", ["N", "W"], ["Y"], kernel_shape=[ksize, ksize],
                         strides=[stride, stride], dilations=[1, 1], pads=[0, 0, 0, 0], group=group),
    ]
    out_s = (S - ksize) // stride + 1
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, C_in, S, S])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, C_out, out_s, out_s])
    graph = helper.make_graph(nodes, name, [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, "models/{}.onnx".format(name))

    x = (np.random.randn(1, C_in, S, S) * 0.5).astype(np.float32)
    import onnxruntime as ort
    sess = ort.InferenceSession("models/{}.onnx".format(name))
    out = sess.run(["Y"], {"X": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

generate_batchnorm_conv_fold("batchnorm_conv_dense", 8, 16, 10, 3, 1)
generate_batchnorm_conv_fold("batchnorm_conv_depthwise", 8, 8, 10, 3, 8)
generate_batchnorm_conv_fold("batchnorm_conv_grouped", 16, 16, 10, 3, 4)
generate_batchnorm_conv_fold("batchnorm_conv_1x1_mlas", 256, 256, 16, 1, 1)
generate_batchnorm_conv_fold("batchnorm_conv_small_cin", 3, 16, 12, 4, 1, stride=4)  # plain-input patch embedding

# ConvTranspose + Add models for the TransformLayout+Add fusion and the
# deconvolution spatial-chunking path.
def generate_deconv_transform_add():
    import onnxruntime as ort

    class DeconvAdd(nn.Module):
        def __init__(self, out_channels):
            super(DeconvAdd, self).__init__()
            self.deconv = nn.ConvTranspose2d(8, out_channels, kernel_size=3, stride=2, padding=1,
                                             output_padding=1, bias=True)

        def forward(self, x, residual):
            return self.deconv(x) + residual

    def init_deconv(deconv):
        with torch.no_grad():
            deconv.weight.uniform_(-0.5, 0.5)
            deconv.bias.uniform_(-0.2, 0.2)

    def export(model, inputs, input_names, name):
        model.eval()
        path = os.path.join("models", name + ".onnx")
        with torch.no_grad():
            expected = model(*inputs)
            torch.onnx.export(model, inputs, path, input_names=input_names,
                              output_names=["output"], opset_version=13, dynamo=False)
        sess = ort.InferenceSession(path)
        actual = sess.run(None, {n: i.numpy() for n, i in zip(input_names, inputs)})[0]
        max_diff = np.abs(actual - expected.numpy()).max()
        assert max_diff < 1e-5, "PyTorch/onnxruntime mismatch for {}: {}".format(name, max_diff)
        return expected

    torch.manual_seed(7)

    # out_channels = 16 is a multiple of the block size C0 = 8, so the fused Add covers full channel blocks
    deconv_add = DeconvAdd(16)
    init_deconv(deconv_add.deconv)
    x = torch.empty(1, 8, 6, 6).uniform_(-1, 1)
    residual = torch.empty(1, 16, 12, 12).uniform_(-1, 1)
    export(deconv_add, (x, residual), ["input", "residual"], "deconv_transform_add")

    # out_channels = 12 is not a multiple of C0 = 8, so the last channel block is partial
    deconv_add_partial = DeconvAdd(12)
    init_deconv(deconv_add_partial.deconv)
    x = torch.empty(1, 8, 6, 6).uniform_(-1, 1)
    residual = torch.empty(1, 12, 12, 12).uniform_(-1, 1)
    export(deconv_add_partial, (x, residual), ["input", "residual"], "deconv_transform_add_partial")

    # out_channels = C0 = 8 gives a single output channel block (NK1 == 1), so the deconvolution
    # is split into spatial chunks regardless of the number of threads
    deconv_narrow = nn.ConvTranspose2d(4, 8, kernel_size=3, stride=2, padding=1, output_padding=1, bias=True)
    init_deconv(deconv_narrow)
    x = torch.empty(1, 4, 5, 5).uniform_(-1, 1)
    output = export(deconv_narrow, (x,), ["input"], "deconv_spatial_narrow")
    np.save(os.path.join("data", "input_deconv_spatial_narrow.npy"), x.numpy())
    np.save(os.path.join("data", "output_deconv_spatial_narrow.npy"), np.ascontiguousarray(output.numpy()))

    # Same weights as deconv_transform_add with a per-channel [1, 16, 1, 1] residual broadcast over H and W
    residual = torch.empty(1, 16, 1, 1).uniform_(-1, 1)
    x = torch.empty(1, 8, 6, 6).uniform_(-1, 1)
    export(deconv_add, (x, residual), ["input", "residual"], "deconv_transform_add_broadcast")

generate_deconv_transform_add()

# Attention blocks where a Q/K/V projection has no bias. The fused Attention layer still needs the
# full QKV bias, so the missing part becomes zeros.
def generate_attention_missing_bias():
    import onnxruntime as ort

    S, C, H = 6, 16, 2
    D = C // H

    # ViT-style: scores divided by sqrt(D) after Q*K^T (trOCR encoder, BEiT)
    class VitAttention(nn.Module):
        def __init__(self, q_bias, k_bias, v_bias):
            super(VitAttention, self).__init__()
            self.q = nn.Linear(C, C, bias=q_bias)
            self.k = nn.Linear(C, C, bias=k_bias)
            self.v = nn.Linear(C, C, bias=v_bias)

        def heads(self, t):
            return t.reshape(t.shape[0], t.shape[1], H, D).permute(0, 2, 1, 3)

        def forward(self, x):
            q, k, v = self.heads(self.q(x)), self.heads(self.k(x)), self.heads(self.v(x))
            a = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (D ** 0.5), dim=-1)
            o = torch.matmul(a, v).permute(0, 2, 1, 3)
            return o.reshape(o.shape[0], o.shape[1], C)

    # CLIP-style: Q scaled before Q*K^T, batched matmuls on (B*H, S, D)
    class ClipAttention(nn.Module):
        def __init__(self):
            super(ClipAttention, self).__init__()
            self.q = nn.Linear(C, C)
            self.k = nn.Linear(C, C, bias=False)
            self.v = nn.Linear(C, C)

        def heads(self, t, b, s):
            return t.reshape(b, s, H, D).transpose(1, 2).reshape(b * H, s, D)

        def forward(self, x):
            b, s, _ = x.shape
            q = self.heads(self.q(x) * (D ** -0.5), b, s)
            k = self.heads(self.k(x), b, s)
            v = self.heads(self.v(x), b, s)
            a = torch.softmax(torch.bmm(q, k.transpose(1, 2)), dim=-1)
            o = torch.bmm(a, v).reshape(b, H, s, D).transpose(1, 2)
            return o.reshape(b, s, C)

    # timm-style: one qkv projection, split by Reshape + Transpose + Gather
    class CombinedQKVAttention(nn.Module):
        def __init__(self):
            super(CombinedQKVAttention, self).__init__()
            self.qkv = nn.Linear(C, 3 * C, bias=False)

        def forward(self, x):
            b, s, _ = x.shape
            qkv = self.qkv(x).reshape(b, s, 3, H, D).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            a = torch.softmax(torch.matmul(q * (D ** -0.5), k.transpose(-2, -1)), dim=-1)
            o = torch.matmul(a, v).transpose(1, 2)
            return o.reshape(b, s, C)

    def export(model, name):
        for p in model.parameters():
            nn.init.uniform_(p, -0.5, 0.5)
        model.eval()
        x = torch.empty(1, S, C).uniform_(-1, 1)
        path = os.path.join("models", name + ".onnx")
        with torch.no_grad():
            expected = model(x)
            torch.onnx.export(model, x, path, input_names=["input"], output_names=["output"],
                              opset_version=13, dynamo=False)
        actual = ort.InferenceSession(path).run(None, {"input": x.numpy()})[0]
        max_diff = np.abs(actual - expected.numpy()).max()
        assert max_diff < 1e-5, "PyTorch/onnxruntime mismatch for {}: {}".format(name, max_diff)
        np.save(os.path.join("data", "input_" + name + ".npy"), x.numpy())
        np.save(os.path.join("data", "output_" + name + ".npy"), np.ascontiguousarray(expected.numpy()))

    torch.manual_seed(11)
    export(VitAttention(False, False, False), "attention_no_qkv_bias")
    export(VitAttention(True, False, True), "attention_no_k_bias")
    export(ClipAttention(), "clip_attention_no_k_bias")
    export(CombinedQKVAttention(), "attention_combined_qkv_no_bias")

    # K bias is one scalar instead of one value per channel, so it cannot fill the K part of the QKV bias
    class ScalarBiasLinear(nn.Linear):
        def forward(self, x):
            return super(ScalarBiasLinear, self).forward(x) + 0.5

    scalar_k_bias = VitAttention(True, False, True)
    scalar_k_bias.k = ScalarBiasLinear(C, C, bias=False)
    export(scalar_k_bias, "attention_scalar_k_bias")

generate_attention_missing_bias()

# Built with onnx.helper, not a traced PyTorch export, so the QKV reshape target stays a real
# Shape/Gather/Mul/Concat chain instead of being constant-folded by the tracer.
def generate_attention_qkv_grouping():
    import onnxruntime as ort

    def i64(name, arr):
        return numpy_helper.from_array(np.array(arr, dtype=np.int64), name)

    def build(name, merge_seq):
        # merge_seq: reshape to [B, T*S, H, D] if True, else [B*T, S, H, D].
        np.random.seed(0x2026)
        B, T, S, C, H = 2, 3, 5, 8, 2
        D = C // H

        def w(nm):
            return numpy_helper.from_array((np.random.randn(C, C) / np.sqrt(C)).astype(np.float32), nm)

        initializers = [
            w("Wq"), w("Wk"), w("Wv"),
            numpy_helper.from_array(np.float32(np.sqrt(D)), "div_scalar"),
            i64("idx0", 0), i64("idx1", 1), i64("idx2", 2),
            i64("ax0", [0]),
            i64("H_const", [H]), i64("D_const", [D]),
            i64("out_shape", [B, T, S, C]),
        ]

        nodes = [
            helper.make_node("MatMul", ["X", "Wq"], ["Q"]),
            helper.make_node("MatMul", ["X", "Wk"], ["K"]),
            helper.make_node("MatMul", ["X", "Wv"], ["V"]),
            helper.make_node("Shape", ["X"], ["shpX"]),
            helper.make_node("Gather", ["shpX", "idx0"], ["gB"], axis=0),
            helper.make_node("Gather", ["shpX", "idx1"], ["gT"], axis=0),
            helper.make_node("Gather", ["shpX", "idx2"], ["gS"], axis=0),
        ]
        if merge_seq:
            # batch = gB alone; seq = gT * gS (evalDims recurses through the Mul)
            nodes += [
                helper.make_node("Mul", ["gT", "gS"], ["gMerged"]),
                helper.make_node("Unsqueeze", ["gB", "ax0"], ["dim0"]),
                helper.make_node("Unsqueeze", ["gMerged", "ax0"], ["dim1"]),
            ]
        else:
            # batch = gB * gT; seq = gS alone
            nodes += [
                helper.make_node("Mul", ["gB", "gT"], ["gMerged"]),
                helper.make_node("Unsqueeze", ["gMerged", "ax0"], ["dim0"]),
                helper.make_node("Unsqueeze", ["gS", "ax0"], ["dim1"]),
            ]
        nodes += [
            helper.make_node("Concat", ["dim0", "dim1", "H_const", "D_const"], ["qkv_shape"], axis=0),
            helper.make_node("Reshape", ["Q", "qkv_shape"], ["Qr"]),
            helper.make_node("Reshape", ["K", "qkv_shape"], ["Kr"]),
            helper.make_node("Reshape", ["V", "qkv_shape"], ["Vr"]),
            helper.make_node("Transpose", ["Qr"], ["Qt"], perm=[0, 2, 1, 3]),
            helper.make_node("Transpose", ["Kr"], ["Kt"], perm=[0, 2, 3, 1]),
            helper.make_node("Transpose", ["Vr"], ["Vt"], perm=[0, 2, 1, 3]),
            helper.make_node("MatMul", ["Qt", "Kt"], ["QK"]),
            helper.make_node("Div", ["QK", "div_scalar"], ["QKs"]),
            helper.make_node("Softmax", ["QKs"], ["A"], axis=-1),
            helper.make_node("MatMul", ["A", "Vt"], ["AV"]),
            helper.make_node("Transpose", ["AV"], ["AVt"], perm=[0, 2, 1, 3]),
            helper.make_node("Reshape", ["AVt", "out_shape"], ["Y"]),
        ]

        X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [B, T, S, C])
        Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [B, T, S, C])
        graph = helper.make_graph(nodes, name, [X], [Y], initializers)
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        model = onnx.shape_inference.infer_shapes(model)
        path = os.path.join("models", name + ".onnx")
        onnx.save(model, path)

        x = (np.random.randn(B, T, S, C) * 0.5).astype(np.float32)
        out = ort.InferenceSession(path).run(["Y"], {"X": x})[0]
        np.save(os.path.join("data", "input_" + name + ".npy"), x)
        np.save(os.path.join("data", "output_" + name + ".npy"), out)

    build("attention_qkv_grouping_seq_merge", merge_seq=True)
    build("attention_qkv_grouping_batch_merge", merge_seq=False)

generate_attention_qkv_grouping()

# com.microsoft MultiHeadAttention bias/key_padding_mask support: bias as a packed
# Q/K/V projection bias (dynamic Shape/Slice2 split when hidden size/bias aren't
# statically known, a constant-folded split otherwise) and key_padding_mask lowered
# to an additive attn_mask.
def generate_multi_head_attention_models():
    batch, seq_q, seq_kv, num_heads, head_size = 2, 3, 5, 2, 4
    hidden = num_heads * head_size
    v_hidden = hidden


    def softmax(x, axis=-1):
        x = x - np.max(x, axis=axis, keepdims=True)
        e = np.exp(x)
        return e / np.sum(e, axis=axis, keepdims=True)


    def ref_mha(q, k, v, q_bias, k_bias, v_bias, mask, num_heads, mask_filter_value=-10000.0,
                attention_bias=None):
        b, sq, h = q.shape
        _, skv, _ = k.shape
        hd = h // num_heads
        qq = (q + q_bias).reshape(b, sq, num_heads, hd).transpose(0, 2, 1, 3)
        kk = (k + k_bias).reshape(b, skv, num_heads, hd).transpose(0, 2, 1, 3)
        vv = (v + v_bias).reshape(b, skv, num_heads, hd).transpose(0, 2, 1, 3)
        scale = 1.0 / np.sqrt(hd)
        scores = np.einsum('bhqd,bhkd->bhqk', qq, kk) * scale
        if mask is not None:
            # matches the importer: mask*(-mfv) + mfv -> 1 maps to 0, 0 maps to mfv
            bias_add = mask.astype(np.float32) * (-mask_filter_value) + mask_filter_value
            scores = scores + bias_add[:, None, None, :]
        if attention_bias is not None:
            # already additive, summed with the key_padding_mask bias rather than replacing it
            scores = scores + attention_bias
        probs = softmax(scores, axis=-1)
        out = np.einsum('bhqk,bhkd->bhqd', probs, vv)
        out = out.transpose(0, 2, 1, 3).reshape(b, sq, h)
        return out


    def save_npy(basename, idx, arr, is_input=True):
        if is_input:
            path = f"data/input_{basename}_{idx}.npy"
        else:
            path = f"data/output_{basename}.npy"
        np.save(path, arr)
        print("wrote", path, arr.shape, arr.dtype)


    def build_model(basename, use_bias, use_mask, seed, mask_filter_value=None):
        rng = np.random.RandomState(seed)
        q = rng.randn(batch, seq_q, hidden).astype(np.float32)
        k = rng.randn(batch, seq_kv, hidden).astype(np.float32)
        v = rng.randn(batch, seq_kv, v_hidden).astype(np.float32)

        inputs_vi = [
            helper.make_tensor_value_info('query', TensorProto.FLOAT, [batch, seq_q, hidden]),
            helper.make_tensor_value_info('key', TensorProto.FLOAT, [batch, seq_kv, hidden]),
            helper.make_tensor_value_info('value', TensorProto.FLOAT, [batch, seq_kv, v_hidden]),
        ]
        node_inputs = ['query', 'key', 'value']
        npy_inputs = [q, k, v]

        q_bias = k_bias = v_bias = np.zeros(hidden, dtype=np.float32)
        if use_bias:
            bias = rng.randn(hidden + hidden + v_hidden).astype(np.float32)
            q_bias, k_bias, v_bias = np.split(bias, [hidden, 2 * hidden])
            inputs_vi.append(helper.make_tensor_value_info(
                'bias', TensorProto.FLOAT, [hidden + hidden + v_hidden]))
            node_inputs.append('bias')
            npy_inputs.append(bias)
        else:
            node_inputs.append('')  # omitted optional

        mask = None
        if use_mask:
            mask = np.ones((batch, seq_kv), dtype=np.int32)
            mask[0, -2:] = 0
            mask[1, -1:] = 0
            inputs_vi.append(helper.make_tensor_value_info(
                'key_padding_mask', TensorProto.INT32, [batch, seq_kv]))
            node_inputs.append('key_padding_mask')
            npy_inputs.append(mask)
        else:
            node_inputs.append('')

        mfv = -10000.0 if mask_filter_value is None else mask_filter_value
        ref = ref_mha(q, k, v, q_bias, k_bias, v_bias, mask, num_heads, mfv)

        for i, arr in enumerate(npy_inputs):
            save_npy(basename, i, arr, is_input=True)
        save_npy(basename, 0, ref, is_input=False)

        out_vi = helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch, seq_q, hidden])
        node_kwargs = dict(domain='com.microsoft', num_heads=num_heads)
        if mask_filter_value is not None:
            node_kwargs['mask_filter_value'] = mask_filter_value
        node = helper.make_node('MultiHeadAttention', node_inputs, ['output'], **node_kwargs)
        graph = helper.make_graph([node], basename, inputs_vi, [out_vi])
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid('', 18), helper.make_opsetid('com.microsoft', 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = f"models/{basename}.onnx"
        onnx.save(model, path)
        print("wrote", path)
        return len(npy_inputs)


    def build_projected_model(basename, seed):
        """Q/K/V come from in-graph MatMul projections (real HF-export layout), not graph
        inputs - the case the static import-time shape read used to reject."""
        rng = np.random.RandomState(seed)
        hs = rng.randn(batch, seq_kv, hidden).astype(np.float32)
        Wq = (rng.randn(hidden, hidden) / np.sqrt(hidden)).astype(np.float32)
        Wk = (rng.randn(hidden, hidden) / np.sqrt(hidden)).astype(np.float32)
        Wv = (rng.randn(hidden, v_hidden) / np.sqrt(hidden)).astype(np.float32)
        bias = rng.randn(hidden + hidden + v_hidden).astype(np.float32)
        q_bias, k_bias, v_bias = np.split(bias, [hidden, 2 * hidden])
        mask = np.ones((batch, seq_kv), dtype=np.int32)
        mask[0, -2:] = 0
        mask[1, -1:] = 0

        q = hs @ Wq
        k = hs @ Wk
        v = hs @ Wv
        ref = ref_mha(q, k, v, q_bias, k_bias, v_bias, mask, num_heads)

        save_npy(basename, 0, hs, is_input=True)
        save_npy(basename, 1, bias, is_input=True)
        save_npy(basename, 2, mask, is_input=True)
        save_npy(basename, 0, ref, is_input=False)

        initializers = [
            numpy_helper.from_array(Wq, 'Wq'),
            numpy_helper.from_array(Wk, 'Wk'),
            numpy_helper.from_array(Wv, 'Wv'),
        ]
        nodes = [
            helper.make_node('MatMul', ['hidden_states', 'Wq'], ['q']),
            helper.make_node('MatMul', ['hidden_states', 'Wk'], ['k']),
            helper.make_node('MatMul', ['hidden_states', 'Wv'], ['v']),
            helper.make_node('MultiHeadAttention', ['q', 'k', 'v', 'bias', 'key_padding_mask'],
                             ['output'], domain='com.microsoft', num_heads=num_heads),
        ]
        inputs_vi = [
            helper.make_tensor_value_info('hidden_states', TensorProto.FLOAT, [batch, seq_kv, hidden]),
            helper.make_tensor_value_info('bias', TensorProto.FLOAT, [hidden + hidden + v_hidden]),
            helper.make_tensor_value_info('key_padding_mask', TensorProto.INT32, [batch, seq_kv]),
        ]
        out_vi = helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch, seq_kv, hidden])
        graph = helper.make_graph(nodes, basename, inputs_vi, [out_vi], initializers)
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid('', 18), helper.make_opsetid('com.microsoft', 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = f"models/{basename}.onnx"
        onnx.save(model, path)
        print("wrote", path)


    def build_fp16_mask_model(basename, seed):
        """Q/K/V cast to float16 in-graph; mask's cast must follow, not stay float32.
        Inputs/output stay float32 on disk - blobFromNPY cannot load <f2."""
        rng = np.random.RandomState(seed)
        # pre-rounded to fp16 precision so the float32 file matches what the cast will produce
        q = rng.randn(batch, seq_q, hidden).astype(np.float16).astype(np.float32)
        k = rng.randn(batch, seq_kv, hidden).astype(np.float16).astype(np.float32)
        v = rng.randn(batch, seq_kv, v_hidden).astype(np.float16).astype(np.float32)
        mask = np.ones((batch, seq_kv), dtype=np.int32)
        mask[0, -2:] = 0
        mask[1, -1:] = 0
        zero_bias = np.zeros(hidden, dtype=np.float32)

        ref = ref_mha(q, k, v, zero_bias, zero_bias, zero_bias, mask, num_heads)

        save_npy(basename, 0, q, is_input=True)
        save_npy(basename, 1, k, is_input=True)
        save_npy(basename, 2, v, is_input=True)
        save_npy(basename, 3, mask, is_input=True)
        save_npy(basename, 0, ref, is_input=False)

        inputs_vi = [
            helper.make_tensor_value_info('query', TensorProto.FLOAT, [batch, seq_q, hidden]),
            helper.make_tensor_value_info('key', TensorProto.FLOAT, [batch, seq_kv, hidden]),
            helper.make_tensor_value_info('value', TensorProto.FLOAT, [batch, seq_kv, v_hidden]),
            helper.make_tensor_value_info('key_padding_mask', TensorProto.INT32, [batch, seq_kv]),
        ]
        out_vi = helper.make_tensor_value_info('output', TensorProto.FLOAT16, [batch, seq_q, hidden])
        nodes = [
            helper.make_node('Cast', ['query'], ['query_f16'], to=TensorProto.FLOAT16),
            helper.make_node('Cast', ['key'], ['key_f16'], to=TensorProto.FLOAT16),
            helper.make_node('Cast', ['value'], ['value_f16'], to=TensorProto.FLOAT16),
            helper.make_node(
                'MultiHeadAttention', ['query_f16', 'key_f16', 'value_f16', '', 'key_padding_mask'],
                ['output'], domain='com.microsoft', num_heads=num_heads),
        ]
        graph = helper.make_graph(nodes, basename, inputs_vi, [out_vi])
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid('', 18), helper.make_opsetid('com.microsoft', 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = f"models/{basename}.onnx"
        onnx.save(model, path)
        print("wrote", path)


    def build_const_bias_model(basename, seed):
        """Q/K/V are plain graph inputs (known hidden size) and bias is a true ONNX initializer
        (constant), so the importer's static bias-split path should fire - no runtime Shape/Slice2,
        net stays shape-inferable past this node."""
        rng = np.random.RandomState(seed)
        q = rng.randn(batch, seq_q, hidden).astype(np.float32)
        k = rng.randn(batch, seq_kv, hidden).astype(np.float32)
        v = rng.randn(batch, seq_kv, v_hidden).astype(np.float32)
        bias = rng.randn(hidden + hidden + v_hidden).astype(np.float32)
        q_bias, k_bias, v_bias = np.split(bias, [hidden, 2 * hidden])
        ref = ref_mha(q, k, v, q_bias, k_bias, v_bias, None, num_heads)

        save_npy(basename, 0, q, is_input=True)
        save_npy(basename, 1, k, is_input=True)
        save_npy(basename, 2, v, is_input=True)
        save_npy(basename, 0, ref, is_input=False)

        initializers = [numpy_helper.from_array(bias, 'bias')]
        inputs_vi = [
            helper.make_tensor_value_info('query', TensorProto.FLOAT, [batch, seq_q, hidden]),
            helper.make_tensor_value_info('key', TensorProto.FLOAT, [batch, seq_kv, hidden]),
            helper.make_tensor_value_info('value', TensorProto.FLOAT, [batch, seq_kv, v_hidden]),
        ]
        out_vi = helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch, seq_q, hidden])
        node = helper.make_node('MultiHeadAttention', ['query', 'key', 'value', 'bias'], ['output'],
                                domain='com.microsoft', num_heads=num_heads)
        graph = helper.make_graph([node], basename, inputs_vi, [out_vi], initializers)
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid('', 18), helper.make_opsetid('com.microsoft', 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = f"models/{basename}.onnx"
        onnx.save(model, path)
        print("wrote", path)


    def build_in_graph_mask_model(basename, seed):
        """key_padding_mask arrives as int64 and is Cast to int32 before MultiHeadAttention, so
        its Arg is a node output (unknown rank at import), not a shaped graph input - the one
        case the importer's rank check used to reject outright."""
        rng = np.random.RandomState(seed)
        q = rng.randn(batch, seq_q, hidden).astype(np.float32)
        k = rng.randn(batch, seq_kv, hidden).astype(np.float32)
        v = rng.randn(batch, seq_kv, v_hidden).astype(np.float32)
        mask64 = np.ones((batch, seq_kv), dtype=np.int64)
        mask64[0, -2:] = 0
        mask64[1, -1:] = 0
        zero_bias = np.zeros(hidden, dtype=np.float32)
        ref = ref_mha(q, k, v, zero_bias, zero_bias, zero_bias, mask64, num_heads)

        save_npy(basename, 0, q, is_input=True)
        save_npy(basename, 1, k, is_input=True)
        save_npy(basename, 2, v, is_input=True)
        save_npy(basename, 3, mask64, is_input=True)
        save_npy(basename, 0, ref, is_input=False)

        inputs_vi = [
            helper.make_tensor_value_info('query', TensorProto.FLOAT, [batch, seq_q, hidden]),
            helper.make_tensor_value_info('key', TensorProto.FLOAT, [batch, seq_kv, hidden]),
            helper.make_tensor_value_info('value', TensorProto.FLOAT, [batch, seq_kv, v_hidden]),
            helper.make_tensor_value_info('attention_mask', TensorProto.INT64, [batch, seq_kv]),
        ]
        out_vi = helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch, seq_q, hidden])
        nodes = [
            helper.make_node('Cast', ['attention_mask'], ['mask_i32'], to=TensorProto.INT32),
            helper.make_node('MultiHeadAttention', ['query', 'key', 'value', '', 'mask_i32'],
                             ['output'], domain='com.microsoft', num_heads=num_heads),
        ]
        graph = helper.make_graph(nodes, basename, inputs_vi, [out_vi])
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid('', 18), helper.make_opsetid('com.microsoft', 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = f"models/{basename}.onnx"
        onnx.save(model, path)
        print("wrote", path)


    def build_mask_and_attention_bias_model(basename, seed):
        """key_padding_mask and attention_bias both set, so the importer must sum the two
        additive masks (mask_add branch in parseMultiHeadAttention) instead of one silently
        overriding the other."""
        rng = np.random.RandomState(seed)
        q = rng.randn(batch, seq_q, hidden).astype(np.float32)
        k = rng.randn(batch, seq_kv, hidden).astype(np.float32)
        v = rng.randn(batch, seq_kv, v_hidden).astype(np.float32)
        mask = np.ones((batch, seq_kv), dtype=np.int32)
        mask[0, -2:] = 0
        mask[1, -1:] = 0
        attn_bias = (rng.randn(batch, num_heads, seq_q, seq_kv) * 0.1).astype(np.float32)
        zero_bias = np.zeros(hidden, dtype=np.float32)
        ref = ref_mha(q, k, v, zero_bias, zero_bias, zero_bias, mask, num_heads,
                     attention_bias=attn_bias)

        save_npy(basename, 0, q, is_input=True)
        save_npy(basename, 1, k, is_input=True)
        save_npy(basename, 2, v, is_input=True)
        save_npy(basename, 3, mask, is_input=True)
        save_npy(basename, 4, attn_bias, is_input=True)
        save_npy(basename, 0, ref, is_input=False)

        inputs_vi = [
            helper.make_tensor_value_info('query', TensorProto.FLOAT, [batch, seq_q, hidden]),
            helper.make_tensor_value_info('key', TensorProto.FLOAT, [batch, seq_kv, hidden]),
            helper.make_tensor_value_info('value', TensorProto.FLOAT, [batch, seq_kv, v_hidden]),
            helper.make_tensor_value_info('key_padding_mask', TensorProto.INT32, [batch, seq_kv]),
            helper.make_tensor_value_info(
                'attention_bias', TensorProto.FLOAT, [batch, num_heads, seq_q, seq_kv]),
        ]
        out_vi = helper.make_tensor_value_info('output', TensorProto.FLOAT, [batch, seq_q, hidden])
        node = helper.make_node(
            'MultiHeadAttention',
            ['query', 'key', 'value', '', 'key_padding_mask', 'attention_bias'],
            ['output'], domain='com.microsoft', num_heads=num_heads)
        graph = helper.make_graph([node], basename, inputs_vi, [out_vi])
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid('', 18), helper.make_opsetid('com.microsoft', 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = f"models/{basename}.onnx"
        onnx.save(model, path)
        print("wrote", path)


    n1 = build_model("multi_head_attention_bias", use_bias=True, use_mask=False, seed=10)
    n2 = build_model("multi_head_attention_key_padding_mask", use_bias=False, use_mask=True, seed=11,
                     mask_filter_value=-50000.0)
    n3 = build_model("multi_head_attention_bias_key_padding_mask", use_bias=True, use_mask=True, seed=12)
    build_projected_model("multi_head_attention_bias_projected", seed=13)
    build_fp16_mask_model("multi_head_attention_key_padding_mask_fp16", seed=14)
    build_const_bias_model("multi_head_attention_bias_const", seed=15)
    build_in_graph_mask_model("multi_head_attention_key_padding_mask_in_graph", seed=16)
    build_mask_and_attention_bias_model("multi_head_attention_key_padding_mask_attention_bias", seed=17)
    print("input counts:", n1, n2, n3)

generate_multi_head_attention_models()

# com.microsoft RotaryEmbedding: inputs are (input, position_ids, cos_cache, sin_cache), a 3D input
# may leave num_heads at 0 (head size = 2 * cache width) and position_ids may be one start position.
# The numpy reference matches onnxruntime 1.30.
def generate_rotary_embedding_ms_models():
    def ref(x4, cos, sin, pos, interleaved, rdim):
        # x4: (B, S, N, H), pos: (B, S)
        half = rdim // 2
        c = cos[pos][:, :, None, :half]
        s = sin[pos][:, :, None, :half]
        out = x4.copy()
        xr = x4[..., :rdim]
        if interleaved:
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            out[..., 0:rdim:2] = x1 * c - x2 * s
            out[..., 1:rdim:2] = x1 * s + x2 * c
        else:
            x1, x2 = xr[..., :half], xr[..., half:]
            out[..., :half] = x1 * c - x2 * s
            out[..., half:rdim] = x1 * s + x2 * c
        return out

    def build(name, is_4d, interleaved, num_heads_attr, rdim_attr, start_pos, seed):
        B, S, N, H, M = 2, 3, 4, 8, 16
        rdim = rdim_attr if rdim_attr > 0 else H
        rng = np.random.RandomState(seed)
        x4 = rng.randn(B, S, N, H).astype(np.float32)
        cos = rng.randn(M, rdim // 2).astype(np.float32)
        sin = rng.randn(M, rdim // 2).astype(np.float32)
        if start_pos is None:
            pos = rng.randint(0, M, size=(B, S)).astype(np.int64)
            pos_full = pos
        else:
            pos = np.array([start_pos], dtype=np.int64)
            pos_full = np.tile(np.arange(start_pos, start_pos + S, dtype=np.int64), (B, 1))
        y4 = ref(x4, cos, sin, pos_full, interleaved, rdim)
        if is_4d:
            x, y = x4.transpose(0, 2, 1, 3).copy(), y4.transpose(0, 2, 1, 3).copy()
        else:
            x, y = x4.reshape(B, S, N * H), y4.reshape(B, S, N * H)

        node = helper.make_node("RotaryEmbedding", ["x", "position_ids", "cos_cache", "sin_cache"], ["y"],
                                domain="com.microsoft", interleaved=int(interleaved),
                                num_heads=num_heads_attr, rotary_embedding_dim=rdim_attr)
        graph = helper.make_graph([node], name, [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape)),
            helper.make_tensor_value_info("position_ids", TensorProto.INT64, list(pos.shape)),
            helper.make_tensor_value_info("cos_cache", TensorProto.FLOAT, list(cos.shape)),
            helper.make_tensor_value_info("sin_cache", TensorProto.FLOAT, list(sin.shape)),
        ], [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(y.shape))])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17),
                                                        helper.make_opsetid("com.microsoft", 1)])
        onnx.save(model, "models/" + name + ".onnx")
        for i, arr in enumerate([x, pos, cos, sin]):
            np.save("data/input_%s_%d.npy" % (name, i), arr)
        np.save("data/output_%s.npy" % name, y)
        print("wrote", name)

    # SmolVLM-style: 3D input, num_heads=0, per-token positions
    build("rotary_embedding_ms_3d_infer_heads", False, False, 0, 0, None, seed=20)
    build("rotary_embedding_ms_4d_interleaved", True, True, 0, 0, None, seed=21)
    build("rotary_embedding_ms_start_position_rotary_dim", False, False, 4, 4, 5, seed=22)

generate_rotary_embedding_ms_models()

# com.microsoft Attention with the spec's int32 [B, S] 0/1 mask_index (graph input and constant),
# without a bias or with empty optional inputs, and decomposed attention written as
# Add(mask, scores), which OpenCV fuses into one Attention layer. onnxruntime gives the references.
def generate_attention_mask_models():
    import onnxruntime as ort

    batch, seq, num_heads, head_size = 2, 7, 2, 8
    hidden = num_heads * head_size
    rng = np.random.RandomState(42)
    x = rng.uniform(-1, 1, (batch, seq, hidden)).astype(np.float32)
    w = rng.uniform(-0.5, 0.5, (hidden, 3 * hidden)).astype(np.float32)
    b = rng.uniform(-0.2, 0.2, (3 * hidden,)).astype(np.float32)
    mask = np.ones((batch, seq), dtype=np.int32)
    mask[0, 5:] = 0
    mask[1, 3:] = 0

    x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [batch, seq, hidden])
    mask_info = helper.make_tensor_value_info("M", TensorProto.INT32, [batch, seq])
    w_init = numpy_helper.from_array(w, "W")
    b_init = numpy_helper.from_array(b, "B")

    def save(name, nodes, inputs, initializers, feeds):
        y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [batch, seq, hidden])
        graph = helper.make_graph(nodes, name, inputs, [y_info], initializer=initializers)
        model = helper.make_model(graph, opset_imports=[
            helper.make_opsetid("", 18), helper.make_opsetid("com.microsoft", 1)])
        model.ir_version = 9
        onnx.checker.check_model(model)
        path = os.path.join("models", name + ".onnx")
        onnx.save(model, path)
        out = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, dict(feeds))[0]
        if len(feeds) == 1:
            np.save(os.path.join("data", "input_" + name + ".npy"), feeds[0][1])
        else:
            for i, (_, arr) in enumerate(feeds):
                np.save(os.path.join("data", "input_%s_%d.npy" % (name, i)), arr)
        np.save(os.path.join("data", "output_" + name + ".npy"), out)
        print("wrote", path, out.shape)

    def attention(inputs, **attrs):
        return helper.make_node("Attention", inputs, ["Y"], domain="com.microsoft",
                                num_heads=num_heads, qkv_hidden_sizes=[hidden] * 3, **attrs)

    save("attention_mask_input", [attention(["X", "W", "B", "M"])], [x_info, mask_info],
         [w_init, b_init], [("X", x), ("M", mask)])
    save("attention_mask_const", [attention(["X", "W", "B", "M"], mask_filter_value=-3.0)], [x_info],
         [w_init, b_init, numpy_helper.from_array(mask, "M")], [("X", x)])
    save("attention_no_bias_mask", [attention(["X", "W", "", "M"])], [x_info, mask_info],
         [w_init], [("X", x), ("M", mask)])
    save("attention_trailing_empty_mask", [attention(["X", "W", "B", ""])], [x_info],
         [w_init, b_init], [("X", x)])
    save("attention_no_bias", [attention(["X", "W"])], [x_info], [w_init], [("X", x)])
    save("attention_empty_bias", [attention(["X", "W", ""])], [x_info], [w_init], [("X", x)])

    # Decomposed self-attention with the mask as the first input of Add(mask, scores)
    additive_mask = rng.uniform(-3, 0, (batch, 1, seq, seq)).astype(np.float32)
    initializers = [
        numpy_helper.from_array(np.array([np.sqrt(head_size)], dtype=np.float32), "scale"),
        numpy_helper.from_array(np.array([batch, seq, num_heads, head_size], dtype=np.int64), "qkv_shape"),
        numpy_helper.from_array(np.array([batch, seq, hidden], dtype=np.int64), "out_shape"),
    ]
    nodes = []
    for i, (t, perm) in enumerate(zip("QKV", ([0, 2, 1, 3], [0, 2, 3, 1], [0, 2, 1, 3]))):
        initializers += [numpy_helper.from_array(w[:, i * hidden:(i + 1) * hidden].copy(), "W" + t),
                         numpy_helper.from_array(b[i * hidden:(i + 1) * hidden].copy(), "B" + t)]
        nodes += [helper.make_node("MatMul", ["X", "W" + t], [t + "m"]),
                  helper.make_node("Add", [t + "m", "B" + t], [t + "a"]),
                  helper.make_node("Reshape", [t + "a", "qkv_shape"], [t + "r"]),
                  helper.make_node("Transpose", [t + "r"], [t + "t"], perm=perm)]
    nodes += [helper.make_node("MatMul", ["Qt", "Kt"], ["scores"]),
              helper.make_node("Div", ["scores", "scale"], ["scaled"]),
              helper.make_node("Add", ["M", "scaled"], ["masked"]),
              helper.make_node("Softmax", ["masked"], ["probs"], axis=-1),
              helper.make_node("MatMul", ["probs", "Vt"], ["ctx"]),
              helper.make_node("Transpose", ["ctx"], ["ctx_t"], perm=[0, 2, 1, 3]),
              helper.make_node("Reshape", ["ctx_t", "out_shape"], ["Y"])]
    save("attention_bert_mask_add_first", nodes,
         [x_info, helper.make_tensor_value_info("M", TensorProto.FLOAT, [batch, 1, seq, seq])],
         initializers, [("X", x), ("M", additive_mask)])

generate_attention_mask_models()

def generate_deconv_gemm():
    import onnxruntime as ort

    def export(deconv, x, name):
        with torch.no_grad():
            deconv.weight.uniform_(-0.5, 0.5)
            deconv.bias.uniform_(-0.2, 0.2)
        deconv.eval()
        path = os.path.join("models", name + ".onnx")
        with torch.no_grad():
            expected = deconv(x)
            torch.onnx.export(deconv, x, path, input_names=["input"], output_names=["output"],
                              opset_version=13, dynamo=False)
        actual = ort.InferenceSession(path).run(None, {"input": x.numpy()})[0]
        max_diff = np.abs(actual - expected.numpy()).max()
        assert max_diff < 1e-5, "PyTorch/onnxruntime mismatch for {}: {}".format(name, max_diff)
        np.save(os.path.join("data", "input_" + name + ".npy"), x.numpy())
        np.save(os.path.join("data", "output_" + name + ".npy"), np.ascontiguousarray(expected.numpy()))

    torch.manual_seed(5)

    # kernel == stride: every output pixel gets exactly one tap (SAM decoder upsampling);
    # 20 output channels leave the last channel block partial
    export(nn.ConvTranspose2d(16, 20, kernel_size=2, stride=2), torch.empty(1, 16, 6, 5).uniform_(-1, 1),
           "deconv_k2s2")

    # overlapping taps with 40 output channels, split into several channel chunks, the last one partial
    export(nn.ConvTranspose2d(16, 40, kernel_size=3, stride=2, padding=1, output_padding=1),
           torch.empty(1, 16, 7, 6).uniform_(-1, 1), "deconv_overlap_chunks")

    # two groups of 6 input channels, so the second group starts inside a channel block
    export(nn.ConvTranspose2d(12, 48, kernel_size=4, stride=2, padding=1, groups=2),
           torch.empty(2, 12, 5, 6).uniform_(-1, 1), "deconv_overlap_groups")

generate_deconv_gemm()

def generate_deconv_empty():
    # Dynamic N/H/W for zero-size inputs. Bias is arange(12), so an output made only of bias is easy
    # to check; 12 output channels leave the last channel block partial.
    def export(name, kernel):
        cin, cout = 4, 12
        w = np.random.uniform(-0.5, 0.5, (cin, cout, kernel, kernel)).astype(np.float32)
        b = np.arange(cout, dtype=np.float32)
        node = onnx.helper.make_node("ConvTranspose", ["input", "weight", "bias"], ["output"],
                                     kernel_shape=[kernel, kernel])
        graph = onnx.helper.make_graph(
            [node], name,
            [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, ["n", cin, "h", "w"])],
            [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, ["n", cout, "oh", "ow"])],
            [onnx.numpy_helper.from_array(w, "weight"), onnx.numpy_helper.from_array(b, "bias")])
        model = onnx.helper.make_model(graph, producer_name=name, opset_imports=[onnx.helper.make_opsetid("", 13)])
        onnx.checker.check_model(model)
        onnx.save(model, os.path.join("models", name + ".onnx"))

    np.random.seed(7)
    export("deconv_empty_k1", 1)  # H = 0 gives an empty output
    export("deconv_empty_k3", 3)  # H = 0 gives two output rows of pure bias

generate_deconv_empty()

def generate_convtranspose_perf():
    # Single-node models for perf_convtranspose.cpp. The weights come from ConstantOfShape, which
    # the importer folds into constants, so each model stays a few hundred bytes.
    def export(name, cin, cout, kernel, stride, pad, out_pad, groups, size):
        def constant(out, shape, value):
            return [onnx.helper.make_node("Constant", [], [out + "_shape"],
                                          value=onnx.numpy_helper.from_array(np.array(shape, np.int64))),
                    onnx.helper.make_node("ConstantOfShape", [out + "_shape"], [out],
                                          value=onnx.helper.make_tensor("value", onnx.TensorProto.FLOAT, [1], [value]))]
        nodes = constant("W", [cin, cout // groups, kernel, kernel], 0.01) + constant("B", [cout], 0.1)
        nodes.append(onnx.helper.make_node("ConvTranspose", ["input", "W", "B"], ["output"],
                                           kernel_shape=[kernel, kernel], strides=[stride, stride],
                                           pads=[pad] * 4, output_padding=[out_pad, out_pad], group=groups))
        out_size = (size - 1) * stride - 2 * pad + kernel + out_pad
        graph = onnx.helper.make_graph(
            nodes, name,
            [onnx.helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, cin, size, size])],
            [onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, cout, out_size, out_size])])
        model = onnx.helper.make_model(graph, producer_name=name, opset_imports=[onnx.helper.make_opsetid("", 13)])
        onnx.checker.check_model(model)
        onnx.save(model, os.path.join("models", "convtranspose_perf_" + name + ".onnx"))

    export("sam2_256_64", 256, 64, 2, 2, 0, 0, 1, 64)
    export("sam2_64_32", 64, 32, 2, 2, 0, 0, 1, 128)
    export("sam3_256_64", 256, 64, 2, 2, 0, 0, 1, 72)
    export("sam3_64_32", 64, 32, 2, 2, 0, 0, 1, 144)
    export("unet_256_128_k4s2p1", 256, 128, 4, 2, 1, 0, 1, 32)
    export("gan_128_64_k4s2p1", 128, 64, 4, 2, 1, 0, 1, 64)
    export("128_64_k3s2p1op1", 128, 64, 3, 2, 1, 1, 1, 64)
    export("64_64_k3s1p1", 64, 64, 3, 1, 1, 0, 1, 64)
    export("group4_128_128_k4s2p1", 128, 128, 4, 2, 1, 0, 4, 32)
    export("depthwise_64_k4s2p1", 64, 64, 4, 2, 1, 0, 64, 64)
generate_convtranspose_perf()

def generate_bool_tensor_int32():
    # Test model for test_onnx_importer.cpp: bool_tensor_int32
    # Verifies importing boolean initializers/constants serialized in repeated int32 int32_data.
    bool_init = TensorProto(
        dims=[3],
        data_type=TensorProto.BOOL,
        name="bool_init",
        int32_data=[1, 0, 1]
    )
    node = helper.make_node("Not", inputs=["bool_init"], outputs=["Y"])
    graph = helper.make_graph(
        [node],
        "test_bool_graph",
        inputs=[],
        outputs=[helper.make_tensor_value_info("Y", TensorProto.BOOL, [3])],
        initializer=[bool_init]
    )
    model = helper.make_model(graph, producer_name="opencv_test", opset_imports=[helper.make_opsetid("", 13)])
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join("models", "bool_tensor_int32.onnx"))

    with open(os.path.join("models", "bool_tensor_int32.pb"), "wb") as f:
        f.write(bool_init.SerializeToString())

generate_bool_tensor_int32()

# ########################## LayerNorm + Gather from one external data file ##########################

def generate_layer_norm_external_data():
    np.random.seed(0)
    name = "layer_norm_external_data"
    data_filename = name + ".onnx_data"

    X_data       = np.random.randn(2, 3, 4).astype(np.float32)
    scale_data   = np.random.randn(4).astype(np.float32)
    bias_data    = np.random.randn(4).astype(np.float32)
    indices_data = np.array([0, 2], dtype=np.int64)

    payload = bytearray()
    offsets = {}
    for tensor_name, arr in (("scale", scale_data), ("bias", bias_data), ("indices", indices_data)):
        offsets[tensor_name] = (len(payload), arr.nbytes)
        payload += arr.tobytes()
    # location is resolved against the model's own directory, so the payload sits beside it.
    with open("models/{}".format(data_filename), "wb") as f:
        f.write(payload)

    np_to_onnx = {np.dtype("float32"): TensorProto.FLOAT, np.dtype("int64"): TensorProto.INT64}

    def external_tensor(tensor_name, arr):
        offset, length = offsets[tensor_name]
        tensor = TensorProto()
        tensor.name = tensor_name
        tensor.data_type = np_to_onnx[arr.dtype]
        tensor.dims.extend(arr.shape)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", data_filename), ("offset", str(offset)),
                           ("length", str(length))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        return tensor

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, X_data.shape)
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2, 4])
    nodes = [helper.make_node("LayerNormalization", ["X", "scale", "bias"], ["N"],
                              axis=-1, epsilon=1e-5),
             helper.make_node("Gather", ["N", "indices"], ["Y"], axis=1)]
    initializers = [external_tensor("scale", scale_data), external_tensor("bias", bias_data),
                    external_tensor("indices", indices_data)]
    graph = helper.make_graph(nodes, "LayerNormExternalData", [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save_model(model, "models/{}.onnx".format(name))
    # Checked by path so the external payload resolves beside the model.
    onnx.checker.check_model("models/{}.onnx".format(name))

    import onnxruntime as ort
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(None, {"X": X_data})[0]
    np.save("data/input_{}.npy".format(name), X_data)
    np.save("data/output_{}.npy".format(name), out)

generate_layer_norm_external_data()

# ########################## LayerNorm + Gather at unaligned offsets ##########################

def generate_layer_norm_external_data_unaligned():
    np.random.seed(0)
    name = "layer_norm_external_data_unaligned"
    data_filename = name + ".onnx_data"

    C = 1024
    X_data       = np.random.randn(2, 3, C).astype(np.float32)
    scale_data   = np.random.randn(C).astype(np.float32)
    bias_data    = np.random.randn(C).astype(np.float32)
    indices_data = np.array([0, 2], dtype=np.int64)

    # 100 and 8292 are multiples of 4 but not of 4096; 16392 is a multiple of 8 but not of 4096.
    offsets = {"scale": 100, "bias": 8292, "indices": 16392}
    payload = bytearray()
    for tensor_name, arr in (("scale", scale_data), ("bias", bias_data), ("indices", indices_data)):
        off = offsets[tensor_name]
        assert off >= len(payload), "offsets must be ascending"
        payload += b"\x00" * (off - len(payload))
        payload += arr.tobytes()
    with open("models/{}".format(data_filename), "wb") as f:
        f.write(payload)

    np_to_onnx = {np.dtype("float32"): TensorProto.FLOAT, np.dtype("int64"): TensorProto.INT64}

    def external_tensor(tensor_name, arr):
        tensor = TensorProto()
        tensor.name = tensor_name
        tensor.data_type = np_to_onnx[arr.dtype]
        tensor.dims.extend(arr.shape)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", data_filename), ("offset", str(offsets[tensor_name])),
                           ("length", str(arr.nbytes))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        return tensor

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, X_data.shape)
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 2, C])
    nodes = [helper.make_node("LayerNormalization", ["X", "scale", "bias"], ["N"],
                              axis=-1, epsilon=1e-5),
             helper.make_node("Gather", ["N", "indices"], ["Y"], axis=1)]
    initializers = [external_tensor("scale", scale_data), external_tensor("bias", bias_data),
                    external_tensor("indices", indices_data)]
    graph = helper.make_graph(nodes, "LayerNormExternalDataUnaligned", [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save_model(model, "models/{}.onnx".format(name))
    onnx.checker.check_model("models/{}.onnx".format(name))

    import onnxruntime as ort
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(None, {"X": X_data})[0]
    np.save("data/input_{}.npy".format(name), X_data)
    np.save("data/output_{}.npy".format(name), out)

generate_layer_norm_external_data_unaligned()

# ########################## External data shorter than the declared shape ##########################

def generate_layer_norm_external_data_truncated():
    np.random.seed(0)
    name = "layer_norm_external_data_truncated"
    data_filename = name + ".onnx_data"

    C = 1024
    with open("models/{}".format(data_filename), "wb") as f:
        f.write(b"\x00" * 200)          # scale alone needs 100 + 4096 bytes

    def external_tensor(tensor_name, dtype, dims, offset, length):
        tensor = TensorProto()
        tensor.name = tensor_name
        tensor.data_type = dtype
        tensor.dims.extend(dims)
        tensor.data_location = TensorProto.EXTERNAL
        for key, value in (("location", data_filename), ("offset", str(offset)),
                           ("length", str(length))):
            entry = tensor.external_data.add()
            entry.key, entry.value = key, value
        return tensor

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, C])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, C])
    nodes = [helper.make_node("LayerNormalization", ["X", "scale", "bias"], ["Y"],
                              axis=-1, epsilon=1e-5)]
    initializers = [external_tensor("scale", TensorProto.FLOAT, [C], 100, 4 * C),
                    external_tensor("bias", TensorProto.FLOAT, [C], 100 + 4 * C, 4 * C)]
    graph = helper.make_graph(nodes, "LayerNormExternalDataTruncated", [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save_model(model, "models/{}.onnx".format(name))

generate_layer_norm_external_data_truncated()

def save_with_ort_reference(name, nodes, initializers, x, out_shape):
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, list(x.shape))
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, out_shape)
    graph = helper.make_graph(nodes, name, [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, "models/{}.onnx".format(name))
    import onnxruntime as ort
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(["Y"], {"X": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

def generate_batchnorm_affine_fold(name, C, spatial, mul_shape, add_shape):
    # BatchNorm, then Mul and Add by constants, as in DenseNet: the chain pass folds them into
    # the BatchNorm when they are scalar or per channel. A per-row Mul must stay separate.
    np.random.seed(0x12345)
    S = spatial
    rand = lambda *shape: np.asarray(np.random.randn(*shape), dtype=np.float32)
    initializers = [
        numpy_helper.from_array(np.abs(rand(C)) + 0.5, "gamma"),
        numpy_helper.from_array(rand(C), "beta"),
        numpy_helper.from_array(rand(C) * 0.1, "mean"),
        numpy_helper.from_array(np.abs(rand(C)) + 0.5, "var"),
        numpy_helper.from_array(rand(*mul_shape) + 1.0, "s"),
        numpy_helper.from_array(rand(16, C, 3, 3) / (C * 3), "W"),
    ]
    nodes = [
        helper.make_node("BatchNormalization", ["X", "gamma", "beta", "mean", "var"], ["N"],
                         epsilon=1e-5),
        helper.make_node("Mul", ["N", "s"], ["M"]),
    ]
    last = "M"
    if add_shape is not None:
        initializers.append(numpy_helper.from_array(rand(*add_shape), "b"))
        nodes.append(helper.make_node("Add", ["M", "b"], ["A"]))
        last = "A"
    nodes += [
        helper.make_node("Relu", [last], ["R"]),
        helper.make_node("Conv", ["R", "W"], ["Y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
    ]
    save_with_ort_reference(name, nodes, initializers, rand(1, C, S, S) * 0.5, [1, 16, S, S])

generate_batchnorm_affine_fold("batchnorm_mul_add", 12, 10, (12, 1, 1), ())
# [C,1] on a C x C plane scales rows, so it must not be folded as per channel
generate_batchnorm_affine_fold("batchnorm_mul_rows", 12, 12, (12, 1), None)

def generate_block_layout_fixtures():
    # Layers that keep or avoid block layout without a conversion around them.
    # MaxPool and ConvTranspose precede the op under test, as Conv would absorb it.
    np.random.seed(0x12345)
    rand = lambda *shape: np.asarray(np.random.randn(*shape), dtype=np.float32)
    weights = lambda name, *shape: numpy_helper.from_array(
        rand(*shape) / np.float32(np.sqrt(np.prod(shape[1:]))), name)

    # AveragePool keeps a plain input plain, borders included
    nodes = [helper.make_node("AveragePool", ["X"], ["P"], kernel_shape=[3, 3], strides=[2, 2],
                              pads=[1, 1, 1, 1], count_include_pad=0),
             helper.make_node("AveragePool", ["P"], ["Y"], kernel_shape=[3, 3], strides=[1, 1],
                              pads=[1, 1, 1, 1], count_include_pad=1)]
    save_with_ort_reference("avgpool_plain_input", nodes, [], rand(2, 1, 15, 20), [2, 1, 8, 10])

    # Mul by a scalar between two block layers stays in block layout
    nodes = [helper.make_node("Conv", ["X", "W1"], ["A"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
             helper.make_node("MaxPool", ["A"], ["B"], kernel_shape=[2, 2], strides=[2, 2]),
             helper.make_node("Mul", ["B", "s"], ["M"]),
             helper.make_node("Conv", ["M", "W2"], ["Y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])]
    inits = [weights("W1", 16, 8, 3, 3), weights("W2", 16, 16, 3, 3),
             numpy_helper.from_array(np.array(0.5, np.float32), "s")]
    save_with_ort_reference("eltwise_scalar_block", nodes, inits, rand(1, 8, 12, 12), [1, 16, 6, 6])

    # global average and max pooling read and write block layout; C = 12 has padding lanes
    for C in [12, 16]:
        nodes = [helper.make_node("Conv", ["X", "W"], ["F"], kernel_shape=[3, 3],
                                  pads=[1, 1, 1, 1]),
                 helper.make_node("GlobalAveragePool", ["F"], ["GA"]),
                 helper.make_node("GlobalMaxPool", ["F"], ["GM"]),
                 helper.make_node("Conv", ["GA", "WA"], ["A"], kernel_shape=[1, 1]),
                 helper.make_node("Conv", ["GM", "WM"], ["M"], kernel_shape=[1, 1]),
                 helper.make_node("Concat", ["A", "M"], ["Y"], axis=1)]
        inits = [weights("W", C, 8, 3, 3), weights("WA", 8, C, 1, 1), weights("WM", 8, C, 1, 1)]
        save_with_ort_reference("global_pool_block_c{}".format(C), nodes, inits,
                                rand(1, 8, 10, 10), [1, 16, 1, 1])

    # elementwise ops between a 1-channel block output and Squeeze run after the conversion
    nodes = [helper.make_node("ConvTranspose", ["X", "W"], ["T"], kernel_shape=[2, 2],
                              strides=[2, 2]),
             helper.make_node("Sigmoid", ["T"], ["S"]),
             helper.make_node("Add", ["S", "b"], ["A"]),
             helper.make_node("Squeeze", ["A", "axes"], ["Y"])]
    inits = [weights("W", 8, 1, 2, 2),
             numpy_helper.from_array(np.full((1, 1, 1, 1), 0.25, np.float32), "b"),
             numpy_helper.from_array(np.array([1], np.int64), "axes")]
    save_with_ort_reference("convtranspose_sigmoid_add", nodes, inits, rand(1, 8, 8, 8),
                            [1, 16, 16])

generate_block_layout_fixtures()

def generate_slice_channel_fixtures():
    # Slice on the channel axis between two Convs, its bounds computed from the shape at runtime;
    # a constant cut off whole blocks keeps the plain path.
    np.random.seed(0x12345)
    rand = lambda *shape: np.asarray(np.random.randn(*shape), dtype=np.float32)
    weights = lambda name, *shape: numpy_helper.from_array(
        rand(*shape) / np.float32(np.sqrt(np.prod(shape[1:]))), name)
    ints = lambda name, values: numpy_helper.from_array(np.array(values, np.int64), name)
    conv = lambda inp, w, out, k: helper.make_node("Conv", [inp, w], [out], kernel_shape=[k, k],
                                                   pads=[k // 2] * 4)
    channels = [helper.make_node("Shape", ["A"], ["shape"]),
                helper.make_node("Gather", ["shape", "one"], ["C"], axis=0)]

    # the second half of 64 channels: whole blocks
    nodes = [conv("X", "W1", "A", 3)] + channels + [
        helper.make_node("Div", ["C", "two"], ["half"]),
        helper.make_node("Unsqueeze", ["half", "axis0"], ["starts"]),
        helper.make_node("Unsqueeze", ["C", "axis0"], ["ends"]),
        helper.make_node("Slice", ["A", "starts", "ends", "axes", "steps"], ["S"]),
        conv("S", "W2", "Y", 1)]
    inits = [weights("W1", 64, 8, 3, 3), weights("W2", 16, 32, 1, 1), ints("one", 1),
             ints("two", 2), ints("axis0", [0]), ints("axes", [1]), ints("steps", [1])]
    save_with_ort_reference("slice_channels_block", nodes, inits, rand(1, 8, 12, 12),
                            [1, 16, 12, 12])

    # channels [3, 17) of 20 and rows [1:11:2]: each output block spans two input blocks
    nodes = [conv("X", "W1", "A", 3)] + channels + [
        helper.make_node("Sub", ["C", "c17"], ["cs"]),
        helper.make_node("Sub", ["C", "c3"], ["ce"]),
        helper.make_node("Unsqueeze", ["cs", "axis0"], ["cs1"]),
        helper.make_node("Unsqueeze", ["ce", "axis0"], ["ce1"]),
        helper.make_node("Concat", ["cs1", "row_start"], ["starts"], axis=0),
        helper.make_node("Concat", ["ce1", "row_end"], ["ends"], axis=0),
        helper.make_node("Slice", ["A", "starts", "ends", "axes", "steps"], ["S"]),
        conv("S", "W2", "Y", 1)]
    inits = [weights("W1", 20, 8, 3, 3), weights("W2", 8, 14, 1, 1), ints("one", 1),
             ints("c17", 17), ints("c3", 3), ints("axis0", [0]), ints("row_start", [1]),
             ints("row_end", [11]), ints("axes", [1, 2]), ints("steps", [1, 2])]
    save_with_ort_reference("slice_channels_block_unaligned", nodes, inits, rand(1, 8, 12, 12),
                            [1, 8, 5, 12])

    # constant channels [2, 10) of 16
    nodes = [conv("X", "W1", "A", 3),
             helper.make_node("Slice", ["A", "starts", "ends", "axes"], ["S"]),
             conv("S", "W2", "Y", 1)]
    inits = [weights("W1", 16, 8, 3, 3), weights("W2", 8, 8, 1, 1), ints("starts", [2]),
             ints("ends", [10]), ints("axes", [1])]
    save_with_ort_reference("slice_channels_const_unaligned", nodes, inits, rand(1, 8, 12, 12),
                            [1, 8, 12, 12])

generate_slice_channel_fixtures()


# Models for test_fusion.cpp. Weights come from formula_weights(),
# so the C++ test rebuilds them and computes the expected output itself.
def generate_fast_path_models():
    import onnxruntime as ort

    # Multiples of 1/256 in [-30/256, 30/256], exact in float32; same as formulaWeights() in the test.
    def formula_weights(shape, salt=1):
        i = np.arange(int(np.prod(shape)), dtype=np.int64)
        return ((((i * 37 + salt) % 61) - 30) / 256.0).astype(np.float32).reshape(shape)

    def save(name, nodes, inputs, outputs, inits):
        graph = helper.make_graph(nodes, name,
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in inputs],
            [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs],
            initializer=[numpy_helper.from_array(v, k) for k, v in inits.items()])
        model = helper.make_model(graph, producer_name="opencv_dnn_fast_paths",
                                  opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 8
        onnx.checker.check_model(model)
        path = os.path.join("models", name + ".onnx")
        onnx.save(model, path)
        # Only check that the model runs with the declared output shapes.
        feeds = {n: np.random.uniform(-1, 1, s).astype(np.float32) for n, s in inputs}
        results = ort.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, feeds)
        for (n, s), y in zip(outputs, results):
            assert list(y.shape) == s, "{}: output {} has shape {}".format(name, n, y.shape)

    W = formula_weights
    node = helper.make_node
    silu = lambda x, y: [node("Sigmoid", [x], [x + "_sig"]), node("Mul", [x, x + "_sig"], [y])]
    sizes = lambda *s: np.array(s, np.int64)

    # LayerScale: (X*W + b) * gamma + beta folds into the Gemm. The same chain on S also
    # outputs the MatMul result, so there the Mul must stay.
    save("matmul_channel_affine", [
        node("MatMul", ["X", "W"], ["mm"]),
        node("Add", ["b", "mm"], ["proj_x"]),
        node("Mul", ["proj_x", "gamma"], ["scaled"]),
        node("Add", ["scaled", "beta"], ["Y"]),
        node("MatMul", ["S", "W"], ["mm_s"]),
        node("Add", ["b", "mm_s"], ["proj"]),
        node("Mul", ["proj", "gamma"], ["Y_shared"]),
    ], [("X", [2, 5, 16]), ("S", [2, 5, 16])],
       [("Y", [2, 5, 24]), ("proj", [2, 5, 24]), ("Y_shared", [2, 5, 24])],
       dict(W=W((16, 24)), b=W((24,), 2), gamma=1 + W((24,), 3), beta=W((24,), 4)))

    # A 1x9 kernel (not 3x3), and a 3x3 conv with stride (2, 1) + SiLU and with stride (2, 2).
    # 24 wide, so the stride-2 conv also runs the kernel's 6-pixel inner block.
    save("conv_9tap_and_strided", [
        node("Conv", ["X", "W1"], ["Y_1x9"], kernel_shape=[1, 9], pads=[0, 4, 0, 4]),
        node("Conv", ["X", "W2", "B2"], ["c"], kernel_shape=[3, 3], strides=[2, 1], pads=[0, 1, 1, 2]),
        node("Conv", ["X", "W2", "B2"], ["Y_3x3_s2"], kernel_shape=[3, 3], strides=[2, 2], pads=[0, 1, 1, 2]),
    ] + silu("c", "Y_3x3"), [("X", [1, 16, 12, 24])],
       [("Y_1x9", [1, 16, 12, 24]), ("Y_3x3", [1, 32, 6, 25]), ("Y_3x3_s2", [1, 32, 6, 13])],
       dict(W1=W((16, 16, 1, 9)), W2=W((32, 16, 3, 3), 5), B2=W((32,), 6)))

    # Patch embeddings with 3 input channels (plain-input path): 4x4 + ReLU, and 2x3 without bias.
    # 17x15 is not a multiple of either patch, so the last rows and columns are dropped.
    save("conv_patch_embed", [
        node("Conv", ["X", "W1", "B1"], ["c"], kernel_shape=[4, 4], strides=[4, 4]),
        node("Relu", ["c"], ["Y_4x4"]),
        node("Conv", ["X", "W2"], ["Y_2x3"], kernel_shape=[2, 3], strides=[2, 3]),
    ], [("X", [2, 3, 17, 15])],
       [("Y_4x4", [2, 16, 4, 3]), ("Y_2x3", [2, 8, 8, 5])],
       dict(W1=W((16, 3, 4, 4), 7), B1=W((16,), 8), W2=W((8, 3, 2, 3), 9)))

    # Split of a conv output: aligned (the YOLO C3k2 chain), unaligned, along H, and with no sizes input.
    save("split_block_layout", [
        node("Conv", ["X", "W1", "B1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        node("Split", ["c1", "s_aligned"], ["a", "b"], axis=1),
        node("Conv", ["b", "W2", "B2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        node("Add", ["b", "c2"], ["r"]),
        node("Concat", ["a", "b", "r"], ["Y_aligned"], axis=1),
        node("Split", ["c1", "s_unaligned"], ["u0", "u1"], axis=1),
        node("Concat", ["u1", "u0"], ["Y_unaligned"], axis=1),
        node("Split", ["c1", "s_height"], ["h0", "h1"], axis=2),
        node("Concat", ["h0", "h1"], ["Y_height"], axis=3),
        node("Split", ["c1"], ["d0", "d1"], axis=1),
        node("Concat", ["d1", "d0"], ["Y_default"], axis=1),
    ], [("X", [1, 8, 10, 12])],
       [("Y_aligned", [1, 48, 10, 12]), ("Y_unaligned", [1, 32, 10, 12]), ("Y_height", [1, 32, 5, 24]),
        ("Y_default", [1, 32, 10, 12])],
       dict(W1=W((32, 8, 3, 3)), B1=W((32,), 2), W2=W((16, 16, 3, 3), 5), B2=W((16,), 6),
            s_aligned=sizes(16, 16), s_unaligned=sizes(12, 20), s_height=sizes(5, 5)))

generate_fast_path_models()

def generate_slice_to_split(name="slice_to_split"):
    # rotate_half, in both Slice arities: steps omitted on one pair, given on the other.
    # The second pair lists the tail first, with its Neg ahead of the head Slice.
    np.random.seed(0x12345)
    B, H, S, D = 1, 2, 3, 8
    END = np.iinfo(np.int64).max

    def i64(nm, arr):
        return numpy_helper.from_array(np.array(arr, dtype=np.int64), nm)

    initializers = [i64("s0", [0]), i64("e0", [D // 2]), i64("s1", [D // 2]),
                    i64("e1", [END]), i64("ax", [3]), i64("st", [1])]
    nodes = [
        helper.make_node("Slice", ["X", "s0", "e0", "ax"], ["a1"]),
        helper.make_node("Slice", ["X", "s1", "e1", "ax"], ["a2"]),
        helper.make_node("Neg", ["a2"], ["na2"]),
        helper.make_node("Concat", ["na2", "a1"], ["R"], axis=-1),
        helper.make_node("Slice", ["R", "s1", "e1", "ax", "st"], ["b2"]),
        helper.make_node("Neg", ["b2"], ["nb2"]),
        helper.make_node("Slice", ["R", "s0", "e0", "ax", "st"], ["b1"]),
        helper.make_node("Concat", ["nb2", "b1"], ["Y"], axis=-1),
    ]
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [B, H, S, D])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [B, H, S, D])
    graph = helper.make_graph(nodes, name, [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, "models/{}.onnx".format(name))

    x = (np.random.randn(B, H, S, D) * 0.5).astype(np.float32)
    import onnxruntime as ort
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(["Y"], {"X": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

generate_slice_to_split()

def generate_input_scalar_fold(name="input_scalar_fold"):
    # A scalar Mul before a MatMul and a scalar Div before a Softmax.
    np.random.seed(0x12345)
    S, C = 4, 8

    initializers = [
        numpy_helper.from_array((np.random.randn(C, C) / np.sqrt(C)).astype(np.float32), "W"),
        numpy_helper.from_array(np.float32(0.35355), "mul_scalar"),
        numpy_helper.from_array(np.float32(np.sqrt(C)), "div_scalar"),
    ]
    nodes = [
        helper.make_node("Mul", ["X", "mul_scalar"], ["Xs"]),
        helper.make_node("MatMul", ["Xs", "W"], ["P"]),
        helper.make_node("Div", ["P", "div_scalar"], ["Ps"]),
        helper.make_node("Softmax", ["Ps"], ["Y"], axis=-1),
    ]
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, S, C])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, S, C])
    graph = helper.make_graph(nodes, name, [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    model = onnx.shape_inference.infer_shapes(model)
    onnx.save(model, "models/{}.onnx".format(name))

    x = (np.random.randn(1, S, C) * 0.5).astype(np.float32)
    import onnxruntime as ort
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(["Y"], {"X": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

generate_input_scalar_fold()

def generate_reshape_allowzero_shape(name="reshape_allowzero_shape"):
    # The shape operand is built at runtime from Shape(X), and allowzero=1 makes a 0 in it
    # a zero-size axis, so it must not be folded to a constant that spells "keep" as 0.
    np.random.seed(0x12345)
    initializers = [
        numpy_helper.from_array(np.array(0, dtype=np.int64), "i0"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), "ax0"),
        numpy_helper.from_array(np.array([48], dtype=np.int64), "c48"),
    ]
    nodes = [
        helper.make_node("Shape", ["X"], ["sh"]),
        helper.make_node("Gather", ["sh", "i0"], ["n"], axis=0),
        helper.make_node("Unsqueeze", ["n", "ax0"], ["n1"]),
        helper.make_node("Concat", ["n1", "c48"], ["spec"], axis=0),
        helper.make_node("Reshape", ["X", "spec"], ["Y"], allowzero=1),
    ]
    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, ["n", 4, 12])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["n", 48])
    graph = helper.make_graph(nodes, name, [X], [Y], initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, "models/{}.onnx".format(name))

    x = (np.random.randn(2, 4, 12) * 0.5).astype(np.float32)
    import onnxruntime as ort
    out = ort.InferenceSession("models/{}.onnx".format(name)).run(["Y"], {"X": x})[0]
    np.save("data/input_{}.npy".format(name), x)
    np.save("data/output_{}.npy".format(name), out)

generate_reshape_allowzero_shape()

def generate_fusion_edge_cases():
    np.random.seed(0x12345)
    rand = lambda *shape: np.asarray(np.random.randn(*shape), dtype=np.float32)
    END = np.iinfo(np.int64).max

    def i64(nm, arr):
        return numpy_helper.from_array(np.array(arr, dtype=np.int64), nm)

    # A one-element factor of rank 4 on a rank-3 input raises the MatMul output to rank 4.
    save_with_ort_reference("input_scalar_rank", [
        helper.make_node("Mul", ["X", "c"], ["Xs"]),
        helper.make_node("MatMul", ["Xs", "W"], ["Y"]),
    ], [numpy_helper.from_array(np.full((1, 1, 1, 1), 0.5, np.float32), "c"),
        numpy_helper.from_array(rand(4, 5), "W")], rand(2, 3, 4), [1, 2, 3, 5])

    # The head Slice ends past the axis, which ONNX clamps, so the tail comes out empty.
    save_with_ort_reference("slice_to_split_clamp", [
        helper.make_node("Slice", ["X", "s0", "e0", "ax"], ["a"]),
        helper.make_node("Slice", ["X", "e0", "e1", "ax"], ["b"]),
        helper.make_node("Concat", ["b", "a"], ["Y"], axis=1),
    ], [i64("s0", [0]), i64("e0", [8]), i64("e1", [END]), i64("ax", [1])],
       rand(2, 6), [2, 6])

generate_fusion_edge_cases()

# Pow with an int64 base and a float exponent keeps the base type and truncates toward zero
# (onnxruntime); Florence-2 computes sqrt(num_patches) this way to build a Reshape shape.
def generate_pow_int_base_float_exp_model():
    name = "pow_int_base_float_exp"
    x = np.array([576, 2, 10, 7, 3, 1000], dtype=np.int64)
    y = np.array([0.5, 0.6, 0.5, 2.0, -1.0, 0.333], dtype=np.float32)
    z = np.trunc(np.power(x.astype(np.float64), y.astype(np.float64))).astype(np.float32)
    nodes = [helper.make_node("Pow", ["x", "y"], ["p"]),
             helper.make_node("Cast", ["p"], ["z"], to=TensorProto.FLOAT)]
    graph = helper.make_graph(nodes, name,
                              [helper.make_tensor_value_info("x", TensorProto.INT64, [6]),
                               helper.make_tensor_value_info("y", TensorProto.FLOAT, [6])],
                              [helper.make_tensor_value_info("z", TensorProto.FLOAT, [6])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)]), "models/" + name + ".onnx")
    np.save("data/input_%s_0.npy" % name, x)
    np.save("data/input_%s_1.npy" % name, y)
    np.save("data/output_%s.npy" % name, z)
    print("wrote", name, z)

    # The same with a single constant exponent, as in Florence-2. x = r^2, so x^1.5 = r^3 exactly;
    # an exp(y*log(x)) evaluation can land one ulp below r^3, which truncation turns into r^3 - 1.
    name = "pow_int_base_scalar_exp"
    r = np.arange(2, 66, dtype=np.int64)
    x = r * r
    z = np.trunc(np.power(x.astype(np.float64), 1.5)).astype(np.float32)
    assert np.array_equal(z, (r ** 3).astype(np.float32))
    nodes = [helper.make_node("Pow", ["x", "y"], ["p"]),
             helper.make_node("Cast", ["p"], ["z"], to=TensorProto.FLOAT)]
    graph = helper.make_graph(nodes, name,
                              [helper.make_tensor_value_info("x", TensorProto.INT64, [len(x)])],
                              [helper.make_tensor_value_info("z", TensorProto.FLOAT, [len(x)])],
                              [helper.make_tensor("y", TensorProto.FLOAT, [], [1.5])])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 15)]), "models/" + name + ".onnx")
    np.save("data/input_%s.npy" % name, x)
    np.save("data/output_%s.npy" % name, z)
    print("wrote", name, z)

generate_pow_int_base_float_exp_model()

# An initializer name defined twice (invalid ONNX, seen in Qwen3-VL exports): onnxruntime warns and
# uses the last definition.
def generate_duplicate_initializer_model():
    name = "duplicate_initializer"
    x = np.arange(6, dtype=np.float32).reshape(2, 3)
    w_first = np.full((3,), 1.0, dtype=np.float32)
    w_last = np.array([10.0, 20.0, 30.0], dtype=np.float32)
    graph = helper.make_graph([helper.make_node("Add", ["x", "w"], ["y"])], name,
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 3])],
                              initializer=[numpy_helper.from_array(w_first, "w"),
                                           numpy_helper.from_array(w_last, "w")])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), "models/" + name + ".onnx")
    np.save("data/input_%s.npy" % name, x)
    np.save("data/output_%s.npy" % name, x + w_last)
    print("wrote", name)

    # An erf GELU whose divisor is defined twice: first sqrt(2), which would make it a GELU, then 1.
    # The graph simplifier reads that value to decide on fusion, so it must see the last definition
    # too, or the import would fuse a GELU that onnxruntime does not compute.
    name = "duplicate_initializer_gelu"
    x = np.linspace(-3, 3, 16, dtype=np.float32).reshape(2, 8)
    def c(nm, v):
        return numpy_helper.from_array(np.array(v, dtype=np.float32), nm)
    nodes = [helper.make_node("Div", ["x", "d"], ["xd"]),
             helper.make_node("Erf", ["xd"], ["e"]),
             helper.make_node("Add", ["e", "one"], ["e1"]),
             helper.make_node("Mul", ["x", "e1"], ["m"]),
             helper.make_node("Mul", ["m", "half"], ["y"])]
    graph = helper.make_graph(nodes, name,
                              [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 8])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2, 8])],
                              initializer=[c("d", np.sqrt(2.0)), c("one", 1.0), c("half", 0.5), c("d", 1.0)])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), "models/" + name + ".onnx")
    import math
    erf = np.vectorize(math.erf)
    np.save("data/input_%s.npy" % name, x)
    np.save("data/output_%s.npy" % name, (0.5 * x * (1 + erf(x.astype(np.float64)))).astype(np.float32))
    print("wrote", name)

generate_duplicate_initializer_model()

# Graphs that look like the Normalize, Softplus/Mish and BatchNormalization subgraphs but have a
# different constant (exponent, numerator, added value), so the graph simplifier must not fuse them.
def generate_fusion_wrong_constant_models():
    x = np.random.RandomState(0).uniform(0.2, 2.0, (2, 3, 4)).astype(np.float32)
    const = lambda name, v, dt=np.float32: helper.make_node("Constant", [], [name], value=numpy_helper.from_array(np.array(v, dtype=dt)))
    rng = np.random.RandomState(1)
    w, b, mean, var = [rng.uniform(0.5, 1.5, 3).astype(np.float32) for _ in range(4)]
    s = np.sqrt((x ** 3).sum(axis=1, keepdims=True))
    models = {
        "normalize_pow3_no_fusion": (11, [const("p", 3.0), helper.make_node("Pow", ["x", "p"], ["sq"]),
                                          helper.make_node("ReduceSum", ["sq"], ["s"], axes=[1], keepdims=1),
                                          helper.make_node("Sqrt", ["s"], ["r"]), const("e", 1e-12),
                                          helper.make_node("Add", ["r", "e"], ["a"]), helper.make_node("Div", ["x", "a"], ["y"])],
                                     x / (s + 1e-12)),
        "normalize_numerator2_no_fusion": (10, [helper.make_node("Mul", ["x", "x"], ["sq"]),
                                                helper.make_node("ReduceSum", ["sq"], ["s"], axes=[1], keepdims=1),
                                                helper.make_node("Clip", ["s"], ["c"], min=1e-12, max=1e12),
                                                helper.make_node("Sqrt", ["c"], ["r"]), const("one", 2.0),
                                                helper.make_node("Div", ["one", "r"], ["d"]), helper.make_node("Mul", ["x", "d"], ["y"])],
                                           2.0 * x / np.sqrt((x * x).sum(axis=1, keepdims=True))),
        "mish_add2_no_fusion": (11, [helper.make_node("Exp", ["x"], ["e"]), const("c", 2.0), helper.make_node("Add", ["c", "e"], ["a"]),
                                     helper.make_node("Log", ["a"], ["sp"]), helper.make_node("Tanh", ["sp"], ["t"]),
                                     helper.make_node("Mul", ["t", "x"], ["y"])],
                                x * np.tanh(np.log(np.exp(x) + 2.0))),
        "batch_norm_numerator2_no_fusion": (11, [const("var", var), const("mean", mean), const("w", w), const("b", b), const("A", 2.0),
                                                 const("shape", [1, 3, 1], np.int64),
                                                 helper.make_node("Sqrt", ["var"], ["sq"]), helper.make_node("Div", ["A", "sq"], ["d"]),
                                                 helper.make_node("Mul", ["w", "d"], ["m1"]), helper.make_node("Reshape", ["m1", "shape"], ["r2"]),
                                                 helper.make_node("Mul", ["mean", "m1"], ["mm"]), helper.make_node("Sub", ["b", "mm"], ["sb"]),
                                                 helper.make_node("Reshape", ["sb", "shape"], ["r1"]),
                                                 helper.make_node("Mul", ["x", "r2"], ["mi"]), helper.make_node("Add", ["mi", "r1"], ["y"])],
                                            x * (w * 2.0 / np.sqrt(var)).reshape(1, 3, 1) + (b - mean * w * 2.0 / np.sqrt(var)).reshape(1, 3, 1)),
    }
    for name, (opset, nodes, y) in models.items():
        graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(x.shape))])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)]), "models/" + name + ".onnx")
        np.save("data/input_%s.npy" % name, x)
        np.save("data/output_%s.npy" % name, y.astype(np.float32))
        print("wrote", name)

    # The right value 1, but as a [1,1,1,1] tensor it broadcasts [2,3,4] to [1,2,3,4], so Mish must not be fused.
    name = "mish_rank4_constant_no_fusion"
    nodes = [helper.make_node("Exp", ["x"], ["e"]), const("c", np.ones((1, 1, 1, 1))), helper.make_node("Add", ["e", "c"], ["a"]),
             helper.make_node("Log", ["a"], ["sp"]), helper.make_node("Tanh", ["sp"], ["t"]), helper.make_node("Mul", ["x", "t"], ["y"])]
    y = (x * np.tanh(np.log(np.exp(x) + 1.0))).reshape(1, *x.shape)
    graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(y.shape))])
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)]), "models/" + name + ".onnx")
    np.save("data/input_%s.npy" % name, x)
    np.save("data/output_%s.npy" % name, y.astype(np.float32))
    print("wrote", name)

generate_fusion_wrong_constant_models()

# GELU subgraphs the graph simplifier must handle safely. gelu_value_float_swapped takes its
# constants from Constant(value_float) and has the Add/Mul operands in the other order, and
# gelu_approximation_swapped has the tanh form's constants as second inputs: both crashed the
# importer. gelu_approximation_not_gelu has a different cubic coefficient and must not be fused.
def generate_gelu_subgraph_constants_models():
    import math
    x = np.linspace(-3, 3, 48, dtype=np.float32).reshape(1, 3, 4, 4)
    io = ([helper.make_tensor_value_info("x", TensorProto.FLOAT, list(x.shape))],
          [helper.make_tensor_value_info("y", TensorProto.FLOAT, list(x.shape))])
    erf = np.vectorize(math.erf)
    def tanh_gelu(c):
        return 0.5 * x * (1.0 + np.tanh(0.7978845834732056 * (x + c * x ** 3)))
    def tanh_nodes(c):
        const = lambda name, v: helper.make_node("Constant", [], [name], value=numpy_helper.from_array(np.array(v, dtype=np.float32)))
        return [const("c", c), const("k", 0.7978845834732056), const("one", 1.0), const("half", 0.5),
                helper.make_node("Mul", ["x", "x"], ["x2"]),
                helper.make_node("Mul", ["x", "x2"], ["x3"]),
                helper.make_node("Mul", ["x3", "c"], ["cx3"]),
                helper.make_node("Add", ["x", "cx3"], ["a0"]),
                helper.make_node("Mul", ["a0", "k"], ["ka"]),
                helper.make_node("Tanh", ["ka"], ["t"]),
                helper.make_node("Add", ["t", "one"], ["a1"]),
                helper.make_node("Mul", ["x", "a1"], ["m"]),
                helper.make_node("Mul", ["m", "half"], ["y"])]
    models = {
        "gelu_value_float_swapped": ([helper.make_node("Constant", [], ["s"], value_float=math.sqrt(2.0)),
                                      helper.make_node("Constant", [], ["one"], value_float=1.0),
                                      helper.make_node("Constant", [], ["half"], value_float=0.5),
                                      helper.make_node("Div", ["x", "s"], ["d"]),
                                      helper.make_node("Erf", ["d"], ["e"]),
                                      helper.make_node("Add", ["one", "e"], ["a"]),
                                      helper.make_node("Mul", ["x", "a"], ["m"]),
                                      helper.make_node("Mul", ["half", "m"], ["y"])],
                                     0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))),
        "gelu_approximation_swapped": (tanh_nodes(0.044714998453855515), tanh_gelu(0.044714998453855515)),
        "gelu_approximation_not_gelu": (tanh_nodes(0.02), tanh_gelu(0.02)),
    }
    for name, (nodes, y) in models.items():
        graph = helper.make_graph(nodes, name, *io)
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), "models/" + name + ".onnx")
        np.save("data/input_%s.npy" % name, x)
        np.save("data/output_%s.npy" % name, y.astype(np.float32))
        print("wrote", name)

    # A one-element constant of higher rank broadcasts [2, 3] to [1, 2, 3], so these must not be fused.
    x = np.linspace(-3, 3, 6, dtype=np.float32).reshape(2, 3)
    rank3 = lambda name, v: helper.make_node("Constant", [], [name], value=numpy_helper.from_array(np.full((1, 1, 1), v, dtype=np.float32)))
    gelu = [helper.make_node("Constant", [], ["s"], value_float=math.sqrt(2.0)),
            helper.make_node("Constant", [], ["one"], value_float=1.0), rank3("half", 0.5),
            helper.make_node("Div", ["x", "s"], ["d"]), helper.make_node("Erf", ["d"], ["e"]),
            helper.make_node("Add", ["e", "one"], ["a"]), helper.make_node("Mul", ["x", "a"], ["m"]),
            helper.make_node("Mul", ["m", "half"], ["y"])]
    approx = tanh_nodes(0.044714998453855515)
    approx[0] = rank3("c", 0.044714998453855515)
    models = {
        "gelu_rank3_constant": (gelu, 0.5 * x * (1.0 + erf(x / math.sqrt(2.0)))),
        "gelu_approximation_rank3_constant": (approx, 0.5 * x * (1.0 + np.tanh(0.7978845834732056 * (x + 0.044714998453855515 * x ** 3)))),
    }
    for name, (nodes, y) in models.items():
        graph = helper.make_graph(nodes, name, [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 3])],
                                  [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 3])])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), "models/" + name + ".onnx")
        np.save("data/input_%s.npy" % name, x)
        np.save("data/output_%s.npy" % name, y.reshape(1, 2, 3).astype(np.float32))
        print("wrote", name)

generate_gelu_subgraph_constants_models()
