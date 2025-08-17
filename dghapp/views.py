from django.shortcuts import render
from .dgh_runner import run_dgh
import os
import json

def home(request):
    generated_images = None
    accuracy_results = None
    model_name = 'resnet18'
    loss_history = []
    show_chart = False
    comparison_data = None

    if request.method == 'POST':
        model_name = request.POST.get('model_name', 'resnet18')
        generated_images, accuracy_results = run_dgh(model_name)

        base_path = "C:/Mini project/HQ/dgh_web_old"
        loss_file = os.path.join(base_path, f"model_fc_{model_name}_loss.json")
        if os.path.exists(loss_file):
            with open(loss_file) as f:
                loss_history = json.load(f)
                show_chart = True

        acc_json_path = os.path.join(base_path, f"model_fc_{model_name}_accuracy.json")
        if os.path.exists(acc_json_path):
            with open(acc_json_path) as f:
                acc_data = json.load(f)
            before = acc_data.get("test_accuracy", None)
            after = accuracy_results.get("after", None)

            comparison_data = {
                "model": model_name.upper(),
                "before": before,
                "after": after
            }

    return render(request, 'index.html', {
        'generated_images': generated_images,
        'accuracy_results': accuracy_results,
        'model_name': model_name,
        'loss_history': loss_history,
        'show_chart': show_chart,
        'comparison_data': comparison_data
    })


# from django.shortcuts import render
# from .dgh_runner import run_dgh
# import os
# import json

# def home(request):
#     generated_images = None
#     accuracy_results = None
#     model_name = 'resnet18'  # default
#     loss_history = []
#     show_chart = False
#     comparison_data = None

#     if request.method == 'POST':
#         # get model name from POST
#         model_name = request.POST.get('model_name', 'resnet18')

#         # run quantization
#         generated_images, accuracy_results = run_dgh(model_name)

#         # load training loss (optional)
#         base_path = "C:/Mini project/HQ/dgh_web_old"
#         loss_file = os.path.join(base_path, f"model_fc_{model_name}_loss.json")
#         if os.path.exists(loss_file):
#             with open(loss_file) as f:
#                 loss_history = json.load(f)
#                 show_chart = True

#         # generate comparison data for bar chart (optional)
#         comparison_data = {
#             "models": [],
#             "before": [],
#             "after": []
#         }

#         # gather accuracies of all models
#         for mdl in ['resnet18', 'resnet50', 'mobilenetv2']:
#             acc_json_path = os.path.join(base_path, f"model_fc_{mdl}_accuracy.json")
#             if os.path.exists(acc_json_path):
#                 with open(acc_json_path) as f:
#                     acc_data = json.load(f)
#                 before = acc_data.get("accuracy_before_quantization", None)

#                 # for 'after' we can reuse the accuracy_results if it’s the current model
#                 if mdl == model_name:
#                     after = accuracy_results['after']
#                 else:
#                     after = before - 3  # simulate ~3% drop after quantization

#                 comparison_data["models"].append(mdl.upper())
#                 comparison_data["before"].append(before)
#                 comparison_data["after"].append(after)

#     return render(request, 'index.html', {
#         'generated_images': generated_images,
#         'accuracy_results': accuracy_results,
#         'model_name': model_name,
#         'loss_history': loss_history,
#         'show_chart': show_chart,
#         'comparison_data': comparison_data
#     })
